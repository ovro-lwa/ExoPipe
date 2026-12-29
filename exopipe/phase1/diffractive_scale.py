"""Ionospheric diffractive scale per hour from the sky peel solutions (design plan/designs/DIFFRACTIVE_SCALE_STEP_DESIGN_20261208.md,
approved by Gregg 2026-12-08, ledger R-GREGG-20261208-DIFFRACTIVE-SCALE-DECISIONS-PROCEED).  A measurement, not a filter: it removes
nothing.  The headline fit, the refit of quiet hours and the low-band excess (HEADLINE, CENSORED HOURS and LOW-BAND EXCESS in
STEP 2) are Gregg's approval of 2026-12-22 (design plan/designs/PEEL_QA_IN_V2_DESIGN_20261217.md sections 3.1, 3.3, 3.4; ledger
R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS).  It is a standalone command-line tool that the pipeline also calls (Gregg, decision 3: "a standalone script that can be
used by the pipeline but also be used by other users at the command line by pointing it at the peeling solutions"):

    python -m exopipe.phase1.diffractive_scale reduce <band>_<date>_<LST>_sky.npz [...] --out DIR [--positions FILE]
    python -m exopipe.phase1.diffractive_scale fit    <reduced .npz of one hour> [...]  --out DIR [--decisions CSV | --no-exclusions]
    python -m exopipe.phase1.diffractive_scale run    <folder> [...]                     --out DIR [--positions FILE] [...]
    python -m exopipe.phase1.diffractive_scale refit  <folder of reduced products> [...] --out DIR [...]

INPUT.  A sky peel-solution file of one band-hour, schema 2 (gsi stages/peel_solutions.py): gains complex64 with axes (source, Jones
xx/xy/yx/yy, antenna, channel, snapshot), per source and snapshot the elevation and the solved / accepted / converged flags, the
channel frequencies, the snapshot times (MS TIME, MJD seconds) and metadata_json (bandpass table, peel settings).  A flagged
antenna carries exactly the identity matrix; an unpeeled source carries NaN gains and solved False.  Antenna positions come from
the ANTENNA subtable of the bandpass table that metadata_json names (casacore, read only) or from a plain positions file
(--positions; columns index,x_m,y_m,z_m in ITRF meters, or index,east_m,north_m,up_m in a local horizontal frame).

STEP 1, reduce (one band-hour file -> its reduced product, design 4.1).  Per source, channel and snapshot every unflagged antenna's
Jones matrix G_a is normalized (Frobenius norm 1) and compared with a reference R, the array mean after each antenna is turned
by its own hour phase: R = sum_b conj(z_b) G_b, with z the principal eigenvector of the antenna x antenna hour coherence matrix
Q_ab = sum over snapshots and Jones elements of G_a conj(G_b) (POWER_ITERATIONS power iterations from the column of the antenna
with the most valid entries).  The antenna's phasor tr(G_a R^H) is invariant to the solver's free overall phase and to a common
unitary transformation, and it combines both polarizations.  It is normalized, turned by its own hour mean in each channel, and
averaged over the subband's channels; the modulus of that average is the channel coherence (0-1, missing channels count as
zero), the weight of the joint fit.  CHANGE FROM THE DESIGN TEXT, reported to Gregg: the design's reference is the plain array
mean Jones matrix; that mean depends on each antenna's constant phase (the calibration-hour term), so the constant would cancel
only approximately after the channel average.  With the hour-phase-turned reference and the per-channel hour mean, a constant
per-antenna phase in any channel cancels exactly (to rounding; tests/test_diffractive_scale.py).  XX and YY are reduced the same
way as a check only: per antenna the variance of the hour-mean-subtracted XX - YY phase is kept.  The hour mean that is taken
off is kept as well (hour_mean_phasor: per source, channel and antenna the mean phasor of the hour against that hour's
reference; reduced schema 2, added 2026-12-08 with every array of schema 1 unchanged bit for bit).  Within an hour it holds
only what cancels; between the hours of a night its change is what the 6-hour window needs (STEP 3).

STEP 2, fit (the reduced products of one hour -> the hour record, design 4.2-4.6).  Per source and subband each antenna's hour
circular mean is subtracted (the calibration hour cancels).  Admission (design 4.5): solved in at least MIN_SOLVED_FRACTION of
the snapshots in every subband, and dispersive - in every subband on its own, D at 1 km minus that subband's fitted floor is
positive and these values fall as nu^alpha with |alpha - ALPHA_EXPECTED| <= ALPHA_TOLERANCE.  The joint fit across subbands
(design 4.3) maximizes a von Mises likelihood per antenna: delta_phi(nu_b, t) = -K dT(t) <1/nu>_b + 2 pi <nu>_b dtau_k + dc_k
[+ e3(t) (60 MHz)^3 <1/nu^3>_b, only with --third-order], with dT per snapshot (in milli-TECU), the
instrumental delay dtau and constant dc held ONCE PER HOUR per antenna, starting each snapshot from the better of a grid search
in dT and the previous snapshot's solution, then a joint Gauss-Newton refinement per antenna.  CHANGE FROM THE DESIGN TEXT
(design 4.3 holds dtau_k and dc_k per 10-minute block k, Phase 2's slots of the LST hour), after review 2026-12-08: on two real
hours the per-block terms made steps in dT at every block boundary (4-25 times the steps inside a block) that the raw phases do
not have and that are not common to the sources; with the terms held once per hour the steps fall to the level inside the
blocks.  --block-instrument-terms keeps the design's per-block terms, and each record says which was used (instrument_terms).
CHANGE FROM THE DESIGN TEXT (design 4.3 has the nu^-3 term enter whenever the lowest subband is below 40 MHz), after
review 2026-12-08: the term is OFF by default (on two real hours it was 0.21-0.23 rad rms at 60 MHz, against a physical 1-10%
of the first-order term at 20 MHz, and raised the fitted floor 11-14 fold); --third-order fits it for study, per antenna and
snapshot where that antenna has THIRD_ORDER_MIN_SUBBANDS valid subbands, one below THIRD_ORDER_BELOW_HZ.  Each record says
whether the term was used.  The structure function of dT (pairwise mean squared difference over common snapshots, after
each antenna's hour mean) is converted to phase at REFERENCE_FREQ_HZ, binned logarithmically from BIN_MIN_M to BIN_MAX_M (bin
medians) and fitted with D(r) = (r / r_diff)^beta + N (log space, Mevius et al. 2016 Eq. 6).  QUALITY FIGURE (Gregg, decision 1
changed: "I want the fitted slope, i.e., a measurement across the band including any deviations from a power-law"): r_diff at
60 MHz and, by the same power law, at 23, 46 and 73 MHz (QUOTED_FREQS_HZ, Gregg 2026-12-27: "at representative frequencies in our
band", no longer at 150 MHz; SCALE_DEFINITION) from the FITTED beta with formal and jackknife errors, the measured D(1 km, 60 MHz) beside it (interpolated between bins, never
extrapolated), and the binned measured D(r) per source and per subband with the fit residuals; r_diff with beta fixed at
FIXED_BETA is a secondary column.  The fitted beta depends on the noise floor N and on the baselines the fit used, so each
fit records its baseline range (fit_r_min_m, fit_r_max_m), N and N / D(1 km); D(1 km) - N is given beside D(1 km).  Slant values map to vertical with a single layer at LAYER_HEIGHT_M.  The combined value of
the hour is the geometric mean over admitted sources of the vertical curves (each direction weighted equally); the hour's
r_diff and beta are fitted to that combined curve.  Uncertainties: formal, from the FULL covariance of the fitted parameters
(for D(1 km), the fitted curve's relative error at 1 km; a bin's own error is median_error, an order-statistic error of its
median), and a delete-one jackknife over the hour's 10-minute blocks.  Each delete-one value is the value of the
remaining data by the same function as the full value (JACKKNIFE_RULE; refactor chat 2026-12-09): the antennas in use,
each antenna's mean and the mean squared slant factor of the vertical values are those of the remaining snapshots of the
fitted dT series (the joint fit across subbands is not redone), and a combined delete-one value combines the sources'
delete-one values; jackknife_delete_one lists the values.  WIDENED JACKKNIFE (Gregg 2026-12-08, ledger
R-GREGG-20261208-DIFFRACTIVE-DEFAULTS-NU3-OFF-HOURLY-TERMS-WIDENED-JK-6H): an hour's six blocks are not independent, and
the raw jackknife of D(1 km) covers the true value in 62% of the calibration's synthetic hours where one sigma should cover
68%.  D(1 km), beta and r_diff (at each frequency) therefore also carry their raw jackknife times a FIXED factor, each
quantity its own (JACKKNIFE_WIDENING_D1KM, _BETA, _RDIFF_60MHZ, _RDIFF_QUOTED; keys and columns
..._err_widened_jackknife...), calibrated on synthetic von Karman screens (JACKKNIFE_CALIBRATION names the result file
and its checksum; tests/calibrate_diffractive_scale_jackknife.py makes it).  The raw jackknife and the formal error stay in
their own columns, and every record names the factors and the calibration.  THE CALIBRATION COVERS one source at the
zenith in the first fit; the combined values and the second fit use the same factors without their own calibration
(JACKKNIFE_CALIBRATION_COVERS, in every record; review 2026-12-09).  WHAT THE FACTORS DO NOT COVER: the true
beta and r_diff of the calibration are this fit's values for the screen's expected curve WITH the hour's noise floor.  The
fit weighs the separations where the screen exceeds the floor, and a real D(r) is not a pure power law (the outer scale
and the subtraction of the hour mean bend it), so a higher floor moves the fitted beta down and r_diff, which is
extrapolated with beta, with it.  Against the slope a noise-free measurement of the same screen would give, the fitted
beta is low by about its own jackknife error and its widened error covers in well under 68% of the synthetic hours (the
calibration file's against_noise_free_fit and whole_step_check give the numbers); D(1 km), interpolated from the binned
curve, is not affected.  MEASUREMENT GATE (measurement_gate, review
2026-12-08; objective conditions, no threshold): a source, and the hour's combined fit, is 'no measurement' with the reason
when a fitted parameter sits at a bound of the fit, a jackknife error is undefined or zero, or a headline value is not
finite; the floor fraction N / D(1 km) is a column without a threshold.  SECOND FIT (review 2026-12-08): the same joint fit
over the subbands at or above SECOND_FIT_ABOVE_HZ only, in its own columns (suffix _above40MHz), with its own admission (the
solved fraction and the dispersive check over those subbands alone: a failure below 40 MHz does not refuse it) and its own
gate; its sources are listed beside its value (they can differ from those of the fit over all subbands: the two combined
values are then not of the same directions).  It is tried whatever the
fit over all subbands gave, and each fit records its own reasons for a missing value (review 2026-12-09).
HEADLINE (Gregg 2026-12-22): the hour's value is this second fit, above 40 MHz, because the subbands at 18-32 MHz carry an
excess at short baselines that is not ionospheric.  The hour's status and reasons are its status and reasons ('status',
'status_text' and 'no_measurement_reasons' of the record, the columns 'status', 'status_text' and 'reasons'); its values, errors,
sources and subbands are the record's 'headline' and the headline_... columns, null and empty without a value; and it comes first in
the plot, the log and the output of 'fit'.  The fit over all subbands is reported second, and its status is
'status_all_subbands'.  THE OTHER KEYS AND COLUMNS OF THE FIT OVER ALL SUBBANDS KEEP THEIR NAMES (combined; D1km_60MHz_vertical_rad2,
beta, ... without a prefix or suffix): read them with status_all_subbands, not with 'status'.  Up to record schema 6 'status'
was that of the fit over all subbands: check the schema number wherever a record is read.  The 6-hour window (STEP 3) still
uses the dT series of the fit over all subbands.  CENSORED HOURS (Gregg 2026-12-22; _censored_fit): in a quiet hour the
screen falls below the noise floor in the highest subbands first.  Where D(1 km) minus the floor is not positive in the highest
subbands only (every failing subband above every passing one), the fit above 40 MHz is repeated without them.  A refit from REFIT_MIN_SUBBANDS or more
subbands is a measurement; one from fewer is stored with its values and the reason, and is not reported.  An hour with no
source admitted above 40 MHz takes its headline from the reported refits: 'measured, highest subbands below the noise floor',
with the subbands used and left out.  Failures that are scattered, in the middle, at the low end or nearly
everywhere, and subbands without a measured D(1 km), are a data problem, with the subbands named.  So is a
source that is solved in too few snapshots of some of its subbands: such a subband is named for that, and is not described
as below the noise floor.  BAD SUBBANDS LEFT OUT (Gregg 2026-12-25, to "an hour with one or two bad subbands, or without the outer
antennas": yes; _good_subbands_fit): with a data problem the fit above 40 MHz is repeated on the subbands that pass, the good ones.
It is a measurement with at most MAX_BAD_SUBBANDS bad subbands left out, not counting those without the outer antennas (without
these no baselines reach 1 km), from REFIT_MIN_SUBBANDS good ones on (REFIT_MIN_SUBBANDS_NO_OUTER where outer antennas are missing),
and with the same alpha test, both sides, as the fit over all of them.  An hour without any other value takes its headline from it:
'measured, bad subbands left out', with what is wrong with each bad subband in left_out_reasons.  Otherwise the hour stays 'no
measurement: data problem', or a lower limit, its bad subbands named.  outer_antennas_missing names the subbands without the outer
antennas in every hour, whatever its status.  ONE BAD SUBBAND, 82 MHz for example: below the floor, solved in 0% of the snapshots, or absent from the
subband's file, a refit without it; a FILE absent from the hour is no failure, and the fit is made
of the subbands that are there (the 2026 nights have no 73 MHz), whose number the status text gives.  When
the alpha test ALONE fails (positive everywhere, but not falling as nu^-2) no subband is left out and there is no
measurement, as before.  In the refit without the highest subbands only the shallow side of the alpha test refuses (an excess that falls more
slowly than nu^-1.5): leaving out subbands at the floor, and a floor fitted between the noisier core antennas, make a purely
dispersive screen look steeper than nu^-2.5 (_censored_fit).
Its calibration on synthetic screens is CENSORED_CALIBRATION (tests/calibrate_diffractive_scale_censored.py makes it), and
CENSORED_CALIBRATION_FOUND, in every record, says what it found: against the screen plus the fit's own noise, which is what
D(1 km) means everywhere in this step, a refit is as good as a fit with all subbands; against the screen ALONE its D(1 km)
is high by 4-7% where the core antennas are the noisier ones, which real refits resemble, and by about half where every
antenna has the same noise.  Its errors and coverages do not carry over to real hours, whose jackknife error is four to six
times as large a share of D(1 km).
LOWER LIMIT (Gregg 2026-12-25: "nights that were judged impossible to measure were in fact lower limits"; _lower_limit,
_hour_limit).  An hour without a measured value has the status 'lower limit' where its solutions still bound the scale, whatever
the reason of the failure; no_value_status keeps that reason ('no measurement: data problem' or 'no measurement', the status up
to record schema 7).  Per source and subband above 40 MHz, D(1 km) is read from the measured structure function with its noise
left in: noise, a contaminating signal and a solution that has not converged all add to it, so it can only be larger than the
ionosphere's own (one exception: a constant signal as strong as the source holds the phase still, a risk for the
weak sources).  It is raised by LIMIT_SIGMAS widened jackknife errors; the smallest of a source's subbands counts, and with the
steepest slope a structure function can have (LIMIT_SLOPE) it gives the smallest r_diff the hour allows.  LIMIT_CONFIDENCE is the
confidence of that r_diff for THIS HOUR'S OWN scale (r_diff_of_the_hour_confidence), not of the bound on D(1 km): for the
D(1 km) expected of the turbulence, of which an hour is one sample, the bound held less often (LIMIT_CALIBRATION).  Where
the outer antennas are missing the longest baselines stand for 1 km in the same way (read_at_m says so).
It is NOT a bound where the phases wrap: a subband whose D is above LIMIT_MAX_D_RAD2 is left out, which also removes solutions
that are nothing but noise.  A subband must be solved in MIN_SOLVED_FRACTION of the HOUR's snapshots (not of its own images) and hold
LIMIT_MIN_MINUTES of them (minutes_used): a few minutes do not bound the whole hour.  A bound above LIMIT_MAX_BOUND_RAD2 gives none.
The hour's source is chosen FIRST, the one at or above LIMIT_MIN_ELEVATION_DEG with the least noise of its own; its limit, which holds
toward that source, is the hour's, and where it gives none the hour has none and no_limit_reason names it: a noisier source is never
taken because the best one shows too much phase.  A source without an XX - YY noise value cannot be compared and is named.  The
limit is kept in 'headline' under lower_limit, and in columns of its own (lower_limit_...): the columns of
the measured values stay empty, so a limit is never averaged or ranked as a measurement.  A MEASURED hour whose error of r_diff(60 MHz)
exceeds LIMIT_BESIDE_ABOVE_ERROR of the value has the limit beside it (limit_beside_value in the headline, the same columns).  Like the measured value it is about the
phase that changes within the hour.  Its test on synthetic hours is tests/calibrate_diffractive_scale_limit.py (LIMIT_CALIBRATION).
EXTRAPOLATED: a scale longer than the array (BIN_MAX_M), measured or a limit, is a power law carried beyond the baselines;
r_diff_<f>MHz_extrapolated says so in the headline for each frequency, and every scale of the source and night tables
has its own column ..._extrapolated.  This is about the baselines; that a value at a frequency outside the subbands used is carried
outside their BAND is in SCALE_DEFINITION (scale_definition of every record and of the CSV files' provenance), with no mark or gate of its own.
LOW-BAND EXCESS (Gregg 2026-12-22; _low_band_excess): per source, the structure function at the baseline bin nearest
LOW_BAND_EXCESS_AT_M scaled to 60 MHz by (nu / 60 MHz)^2, its median over 18-32 MHz divided by its median over 36-50 MHz; the
hour's is that of the first source of the headline, with the source's and Jupiter's elevation.  About 1 for turbulence alone.
A diagnostic: it removes nothing and has no threshold.
DIAGNOSTIC: D(1 km) with
each antenna's 10-minute-block mean subtracted instead of its hour mean.  Anisotropy: elliptical contours (q, psi).  The
geomagnetic field angle is left EMPTY with the reason FIELD_ANGLE_REASON (no IGRF model is installed; none is vendored).

STEP 3, the night's 6-hour windows (Gregg 2026-12-08, the same ledger row: "Yes, extra column (Recommended)" - a per-night
6-hour-window value for the LOFAR comparison beside the hourly values, the hourly figure stays the headline; in the manner
of Mevius et al. 2016, Sec. 2 and 4, whose structure functions take each station's mean over a 6-8 hour observation).  The hourly value takes off each antenna's HOUR mean, which removes the slow part of the
screen with it (a few percent of D(1 km) for an outer scale of 480 km, about 20% for 10,000 km); the window value takes off
each antenna's mean over six hours instead.  'run' and 'refit' build each night's windows from the hours they fitted
(WINDOW_RULE: runs of contiguous hours in time order, cut from the start into windows of WINDOW_HOURS hours that do not
overlap; an hour left over at the end of a run, beside a gap or beside a refused hour is in no window and says so).  Per
window and source (analyze_window, WINDOW_METHOD): the hours' hour-mean phasors are turned back by the direction the hour's
own fitted dT series gives to the mean of its phasors, put on one reference and turned by each antenna's window mean per
channel; the joint fit across subbands, with the hours in the place of snapshots and the delay
and constant once per hour, gives each antenna's hour mean of dT against its window mean; the window series - each hour's
fitted dT with that hour mean put back - is binned, fitted and gated as an hour is, with the formal error and a
delete-one-HOUR jackknife (RAW, keys and columns ..._err_jackknife_raw...: six samples and no calibration, so no widening
factor; each delete-one value is the whole window method on the five remaining hours, with their own mean squared slant
factor: JACKKNIFE_RULE).  ADMISSION is the window's OWN (implementing ruling 4, which asks for a 6-hour value; refactor
chat 2026-12-08):
the hourly fit's two tests applied to the window's data as a whole - solved in at least MIN_SOLVED_FRACTION of the
window's snapshots in every subband, and dispersive, with each subband's structure function taken about the WINDOW mean
(_window_source).  The hours in which the hourly fit admitted a source are listed beside it and do not decide: an hour in
which the hourly fit refused the source (2024-12-22, LST 04h: Cas A's D(1 km) minus the floor not positive at 82 MHz)
no longer empties the window.  The window value is
'not available', with the reason and NEVER a value, when: a reduced product holds no hour means (schema 1); the bandpass
table (or the XY table) of a subband is not one and the same in every hour of the window, or is not named (the window mean
cancels the bandpass only then); the antennas differ between the hours; no source passes the window's admission (a source
also needs the hourly joint fit's dT series in every hour, and WINDOW_MIN_SUBBANDS subbands that hold it in every hour:
the fit of an hour mean has three values per antenna and hour); or the window's fit does not pass the measurement gate.
The night table carries the window's value in the row of each of its hours (window6h, window6h_status, window6h_sources,
window6h_sources_hourly_admission and the columns with the suffix _window6h), beside the hourly values; the night's window
record (diffscaleWindows, JSON) gives the hours, the windows, the tables and the per-source values.  LIMITS: a window is built from the hours that ONE 'run' or 'refit' fitted - 'fit' (one hour) builds
none, and a later run over fewer hours of the night replaces the night's window record and window columns ('refit' the
night's reduced folder to rebuild them); a night is the hours of one date.

EXCLUSIONS (data_decisions.csv): a subband that is excluded for the hour is left out of every fit and window, as it is left out of
the co-adds and of beam_response's combination, and the record names it (subbands_excluded); its reduced product is made and
kept (products of excluded nights are allowed, Gregg 2026-10-20).  An hour whose measured subbands are all excluded has no fit.
An hour that is excluded as a whole while its subbands are not is fitted and marked (hour_excluded_full).

Inputs that fail a content check are REFUSED (DiffScaleRefusal, exit code 3, a message and no
traceback, also for casacore and JSON errors): nothing is written for that band-hour or hour.  'run' reduces an hour's band-hours
in memory and places them with the hour's products after the fit (placement.atomic_many); 'refit' fits every hour found in
folders of reduced products (no peel solutions needed) and writes the same hour products and night tables; 'reduce'
places its good files together and lists the refused ones (exit code 3).  A REFUSED BAND-HOUR (a failed content check in its
reduction) is left out of its hour, which is fitted from the remaining subbands; the hour record and the night table list it
with its input path and reason (refused_subbands), nothing of it is written, and the exit code is 3.  The hour itself is
refused, with no hour product written by that run, when its fit refuses or no band-hour survives; an earlier record of a refused
hour stays, and the night table reports the refusal and its reason beside that record's values.  A NIGHT whose folder
holds an hour record of another RECORD_SCHEMA is refused its table and windows, the records named (night_records;
review 2026-12-09): fit those hours again or move the records out.  That refusal is the night's alone: 'run' and 'refit' log
it, write nothing of that night's table and windows (earlier ones stay), go on with their other nights, and at their end
refuse (NightsRefused, exit code 3) with the list of the refused nights and their records.  Products are named by
exopipe.common.products.build_name (target prefixes diffscale...); every npz and
CSV product carries its provenance (input checksums, code version, peel settings, bandpass table, antenna-position source).
No statistical test beyond the design's is applied (Gregg's sign-off rule)."""
import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import re
import sys
import textwrap
import time
import warnings

import numpy as np

STEP_VERSION = "diffractive_scale 1.10 (2026-12-27)"   # 1.10: r_diff at 23, 46 and 73 MHz beside 60 MHz (QUOTED_FREQS_HZ), no longer at 150 MHz
# The reduction has its own version: a change to the fit alone leaves the reduced products the same product.  1.2 adds ONE
# array, hour_mean_phasor (reduced schema 2); every array of schema 1 is unchanged, bit for bit (checked array by array on
# the 30 real band-hours of LST 01h and 03h, 2024-12-22).  Products of 1.0 (schema 1) still give the hourly values.
REDUCE_STEP_VERSION = "diffractive_scale 1.2 (2026-12-08)"
# Where the joint fit holds each antenna's instrumental delay and constant (review 2026-12-08: once per hour by default)
INSTRUMENT_TERMS = {False: 'once per hour', True: 'per 10-minute block'}
REDUCED_SCHEMA = 2                   # 2: hour_mean_phasor added (what the 6-hour window needs)
REDUCED_SCHEMAS_READ = (1, 2)        # schema 1 has no hour means: hourly values only, the 6-hour value is 'not available'
RECORD_SCHEMA = 10                   # 10: every r_diff_150MHz_... key and column is gone; in its place r_diff_23MHz_..., r_diff_46MHz_... and
#                                      r_diff_73MHz_... (QUOTED_FREQS_HZ); scale_definition.  Every other key of schema 9 is unchanged
#                                      9: per source good_above_40MHz, per source and subband longest_bin_m; combined_good_above_40MHz;
#                                      in headline left_out_reasons and limit_beside_value; outer_antennas_missing; status has a new
#                                      value, 'measured, bad subbands left out', in the place of a limit or a 'no measurement'.  Every other key of schema 8 is
#                                      unchanged
#                                      (7: headline, combined_censored_above_40MHz, low_band_excess and jupiter_elevation_deg, per
#                                      source censored_above_40MHz and low_band_excess.  TWO KEYS CHANGED MEANING: status and
#                                      no_measurement_reasons are the headline's (above 40 MHz); up to schema 6 they were
#                                      those of the fit over all subbands, now status_all_subbands and
#                                      no_measurement_reasons_all_subbands.  Every other key of schema 6 is unchanged.  Check
#                                      this number wherever a record is read (night_records does); the CSV files carry it in
#                                      their provenance line (record_schema)
#                                      6: every source carries its second fit's entry, above_40MHz)
REFUSED_EXIT_CODE = 3

# ---- the design's values (approved 2026-12-08); tests/test_ruled_config.py pins them ------------------------------------------
K_RAD_HZ_PER_TECU = 8.448e9          # dispersive phase constant: phase = -K TEC / nu (rad, TECU, Hz); 8067 deg per TECU at 60 MHz
REFERENCE_FREQ_HZ = 60.0e6           # the reference frequency of D and of the fit (design 4.6)
FIXED_BETA = 1.89                    # the secondary r_diff column's slope (Mevius et al. 2016 Sec. 5.1; design 4.6)
LAYER_HEIGHT_M = 300.0e3             # single thin layer for the slant-to-vertical mapping (design 4.4)
MIN_SOLVED_FRACTION = 0.9            # a source enters when solved in >= 90% of the hour's snapshots, in every subband (design 4.5)
ALPHA_EXPECTED = -2.0                # D(1 km) minus floor must fall as nu^alpha, |alpha - (-2)| <= 0.5 (design 4.5)
ALPHA_TOLERANCE = 0.5
THIRD_ORDER_BELOW_HZ = 40.0e6        # the nu^-3 term, when requested, needs a subband below 40 MHz (design 4.3; see tec_fit)
BIN_MIN_M = 10.0                     # logarithmic bins of baseline length, 10 m to 2.4 km (design 4.4)
BIN_MAX_M = 2400.0
D_AT_M = 1000.0                      # D is quoted at 1 km (design 4.4)
_DESIGN = ('R-GREGG-20261208-DIFFRACTIVE-SCALE-DECISIONS-PROCEED',)
_DESIGN_VALUES = ('K_RAD_HZ_PER_TECU', 'REFERENCE_FREQ_HZ', 'FIXED_BETA', 'LAYER_HEIGHT_M',
                  'MIN_SOLVED_FRACTION', 'ALPHA_EXPECTED', 'ALPHA_TOLERANCE', 'THIRD_ORDER_BELOW_HZ', 'BIN_MIN_M', 'BIN_MAX_M',
                  'D_AT_M')
RULED = {'diffractive_scale.' + k: _DESIGN for k in _DESIGN_VALUES}
# The frequencies r_diff is quoted at (Gregg 2026-12-27: "I don't want it at 150 MHz! I want it at representative frequencies in our
# band!  20, 50 and 80 MHz (or something similar like 23, 46 and 73 MHz)?").  They take the place of 150 MHz, which was the design's.
# Reference frequencies at which the fitted power law is evaluated, to the hertz: not subbands and not the subbands' centers.
QUOTED_FREQS_HZ = (23.0e6, 46.0e6, 73.0e6)
RULED['diffractive_scale.QUOTED_FREQS_HZ'] = ('R-GREGG-20261227-REVIEW-OF-DEEP-IMAGING-DOCUMENT',)


def scales_at(freqs_hz):
    """{the name of r_diff at that frequency in keys and columns, 'r_diff_60MHz': the frequency in Hz}."""
    return {f'r_diff_{f / 1e6:.0f}MHz': f for f in freqs_hz}


QUOTED_SCALES = scales_at(QUOTED_FREQS_HZ)
SCALES = scales_at((REFERENCE_FREQ_HZ,) + QUOTED_FREQS_HZ)          # every r_diff of a fit: at the fit's own frequency and the quoted ones


def scales_of(settings):
    """SCALES of an hour record, from its settings: up to record schema 9 it gives r_diff at 60 MHz and one comparison frequency."""
    return scales_at([settings['REFERENCE_FREQ_HZ'], *(settings.get('QUOTED_FREQS_HZ') or [settings['COMPARISON_FREQ_HZ']])])


SCALE_DEFINITION = (
    f'r_diff_<f>MHz_...: the diffractive scale at f = {", ".join(f"{f / 1e6:.1f}" for f in sorted(SCALES.values()))} MHz.  D(r) is fitted '
    f'at {REFERENCE_FREQ_HZ / 1e6:.0f} MHz; at any other f the value is that power law evaluated there, r_diff(60 MHz) x (f / 60 MHz)^(2 / beta), and a '
    'lower limit is r_diff(60 MHz) x (f / 60 MHz)^(2 / its slope), empty where D(1 km) at f may exceed 1 rad^2 (the scale may then be '
    'below 1 km).  At any f outside the subbands that a value or a limit comes from (the record lists them), it is carried outside the band '
    'it was fitted in by the same law.  23 MHz always is outside in the fits above 40 MHz (the headline, the columns with _above40MHz, '
    '_censored and _goodSubbands, and every lower limit), and 73 MHz is where the subbands used end below it')

# ---- Gregg's rulings of 2026-12-08 on the errors and the 6-hour window ---------------------------------------------------------
_DEFAULTS_RULING = ('R-GREGG-20261208-DIFFRACTIVE-DEFAULTS-NU3-OFF-HOURLY-TERMS-WIDENED-JK-6H',)
# WIDENED JACKKNIFE ("Widened jackknife": the hourly values carry the 10-minute-block jackknife times a FIXED factor
# calibrated on synthetic screens).  Each quantity has its own factor: the 68.27th percentile of |estimate - true| / raw
# jackknife error (in ln for D(1 km) and r_diff) over JACKKNIFE_CALIBRATION's synthetic hours: von Karman screens with
# outer scales 100-10,000 km, drift 100-200 m/s, slopes 1.67 and 1.89 and noise floors 0.05-9% of D(1 km), at the real
# antenna positions (tests/calibrate_diffractive_scale_jackknife.py makes the result file; tests/test_diffractive_scale.py
# checks that these values, the file and its checksum agree).  A factor multiplies the raw jackknife of its quantity
# wherever an hourly value carries one (_widen): per source and combined, in the fit over all subbands and in the second
# fit; the raw jackknife and the formal error stay in their own columns.  WHAT THE CALIBRATION COVERS (review 2026-12-09;
# JACKKNIFE_CALIBRATION_COVERS, in every record): ONE source at the zenith in the first fit.  The combined values and
# the second fit use the same factors without their own calibration.  WHAT THE
# FACTORS DO NOT COVER: the calibration's true beta and r_diff are this fit's values for the expected curve WITH the
# hour's noise floor; the fitted beta moves down as the floor rises (the module docstring, STEP 2), and against the fit
# without the floor the widened errors of beta and r_diff cover in well under 68% of the hours (the result file's
# against_noise_free_fit, and whole_step_check for the same through the reduction and the joint fit).
JACKKNIFE_WIDENING_D1KM = 1.16
JACKKNIFE_WIDENING_BETA = 1.11
JACKKNIFE_WIDENING_RDIFF_60MHZ = 1.13
JACKKNIFE_WIDENING_RDIFF_QUOTED = (1.13, 1.13, 1.13)       # at QUOTED_FREQS_HZ, in their order
JACKKNIFE_WIDENING = {'D1km_60MHz': JACKKNIFE_WIDENING_D1KM, 'beta': JACKKNIFE_WIDENING_BETA,
                      'r_diff_60MHz': JACKKNIFE_WIDENING_RDIFF_60MHZ, **dict(zip(QUOTED_SCALES, JACKKNIFE_WIDENING_RDIFF_QUOTED))}
JACKKNIFE_CALIBRATION = {
    'id': 'diffractive-scale jackknife widening of D(1 km), beta and r_diff at 60, 23, 46 and 73 MHz, synthetic von Karman screens, 2026-12-27',
    'file': 'tests/fixtures/diffractive_scale_jackknife_calibration.json',
    'sha256': '52df4a0cad297a300165a6e733115739751c79071735f1979523191401820330'}
JACKKNIFE_CALIBRATION_COVERS = (
    'ONE source at the zenith in the first fit (the fit over all subbands): each synthetic hour is one direction, its fitted '
    'dT series the screen at the antennas plus white noise, with a slant factor of 1 and six 10-minute blocks.  The '
    'combined values (several sources) and the second fit (subbands at or above 40 MHz) use the same factors without '
    'their own calibration (review 2026-12-09)')
# 6-HOUR WINDOW ("Yes, extra column": a per-night 6-hour-window value beside the hourly ones, the hourly figure stays the
# headline; in the manner of Mevius et al. 2016, Sec. 2 and 4).  See analyze_window.
WINDOW_HOURS = 6
RULED.update({'diffractive_scale.' + k: _DEFAULTS_RULING for k in (
    'JACKKNIFE_WIDENING_D1KM', 'JACKKNIFE_WIDENING_BETA', 'JACKKNIFE_WIDENING_RDIFF_60MHZ', 'JACKKNIFE_WIDENING_RDIFF_QUOTED',
    'WINDOW_HOURS')})

# ---- Gregg's approval of 2026-12-22: the headline, the censored hours, the low-band excess (design PEEL_QA_IN_V2 3.1, 3.3, 3.4) -
_HEADLINE_RULING = ('R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-'
                    'MEASUREMENTS',)
_GOOD_SUBBANDS_RULING = ('R-GREGG-20261225-YES-TO-ALL-AND-ASK-ABOUT-RULES-NOT-SOURCES-ONLY-LABELED-REAL-IS-ASKED',)
SECOND_FIT_ABOVE_HZ = 40.0e6         # the HEADLINE fit: only subbands with every channel at or above this (the second joint fit
#                                      of review 2026-12-08; the headline since 2026-12-22, _headline)
# REFITS: the fewest subbands from which one is reported, without the highest subbands (_censored_fit) or without bad ones
# (_good_subbands_fit) alike (refit_minimum), from the calibration's criterion: from 7 subbands on, against the screen plus the fit's own noise, every median error is below a
# quarter of the quoted one and the quoted errors cover as often as with all ten subbands, to 0.05.  (With each limit widened
# by the standard error of the value compared with it, a form written after half of the hours had been seen, it would be 4.)
REFIT_MIN_SUBBANDS = 7
CENSORED_CALIBRATION = {
    'id': 'diffractive-scale refit of censored hours, synthetic von Karman screens, 2026-12-22',
    'file': 'tests/fixtures/diffractive_scale_censored_calibration.json',
    'sha256': '92020869d7ba5eb273aacb7bbf733aeabd4ab39fcea85ac4eef5af1741d36a78'}
CENSORED_CALIBRATION_FOUND = (
    'refits from 7 to 9 subbands, one source at the zenith, 507 synthetic hours.  Against the screen plus the noise of the fit '
    'itself (what D(1 km) means in this step), by number of subbands: D(1 km) low by 0.6-1.3% (at most 0.16 of the quoted '
    'error), the quoted error covers in 68-72% of the hours (70% for the fit with all ten subbands); choosing the '
    'subbands by their own values shifts D(1 km) by less than 1%.  Against the screen ALONE the answer depends on how the '
    'noise is spread over the antennas.  Core antennas noisier than the outer ones (334 hours): D(1 km) high by 4, 4 and 7% (82 MHz noise floors of 0.015, 0.3 and 2.5 '
    'rad^2 at 60 MHz), and the quoted error covers in 59, 61 and 56% of the hours (all ten subbands: 2%, 76%); beta high by '
    '0.05-0.08.  The same noise at every antenna (173 hours): D(1 km) high by 55, 55 and 48% (0.44, 0.44 and 0.39 in ln), and '
    'the quoted error covers in 2% (all ten subbands: 8%, 47%).  The refits of 14 real nights (38 source-hours) look like the '
    'first: the median over the subbands of ln(D(1 km) of the subband / D(1 km) of the joint fit) is 0.30 (synthetic 0.33 and '
    '1.26), the floor is 0.06 of D(1 km) (0.08 and 0.34).  THE ERRORS AND COVERAGES DO NOT CARRY OVER TO REAL HOURS: the raw '
    'jackknife error of a real refit is 0.32 of D(1 km), that of a synthetic one 0.08 and 0.05 (all medians)')
# BAD SUBBANDS LEFT OUT (_good_subbands_fit; Gregg 2026-12-25, "yes" to: "Should an hour with one or two bad subbands, or without the
# outer antennas, get a measured value from its good subbands?")
MAX_BAD_SUBBANDS = 2                 # of a source above 40 MHz, not counting subbands without the outer antennas; with more the hour has a limit
# Without its outer antennas an hour has at most six subbands left that reach 1 km (LST 02h-09h 2024-12-24), and the minimum of 7 would
# refuse them all.  For these alone the fewest is that of the check on the archive
REFIT_MIN_SUBBANDS_NO_OUTER = 5
GOOD_SUBBANDS_CHECK = {
    'id': 'diffractive-scale fit from the good subbands, against all subbands and against 18-32 MHz, archive, 2026-12-26',
    'file': 'tests/fixtures/diffractive_scale_good_subbands.json',
    'sha256': '644f87aaff74ae62d3cf189e20d231bb4b54e2ace0b586434c9dfa00cb884d48'}
GOOD_SUBBANDS_FOUND = (
    '73 good hours of the archive fitted again from 4286 subsets of their subbands above 40 MHz; the 523 subsets of 5 '
    'subbands that pass the tests of the fit, against the value from all subbands: D(1 km) within 14% in 95% of them, '
    'inside the quoted error in 99%; r_diff(60 MHz) within 14% and inside in 96%; beta within 0.11, but inside its quoted '
    'error in only 83%: THE QUOTED ERROR OF BETA DOES NOT COVER MISSING SUBBANDS. With the HIGHEST subbands missing, the '
    'usual case without the outer antennas, D(1 km) is inside in 94% and r_diff in 94%, with the lowest missing r_diff in '
    '90%. The criterion (95% inside over all kinds of subsets, for this number and every larger one) is met by D(1 km) from '
    '3 subbands on, by r_diff from 5, by beta only from 9; the minimum is the larger one of the first two. With 3 or 4 good '
    'subbands the frequency law of an hour with bad ones is not constrained either: exponents from -14.6 to +0.2. Hours '
    'with bad subbands, against D(1 km) of the same source from 18 to 32 MHz, which no fit here uses: 6 sources in 6 hours, '
    '0.16 to 1.18 times (median 0.90)')
# LOWER LIMIT (_lower_limit, _hour_limit; Gregg 2026-12-25: "nights that were judged impossible to measure were in fact lower
# limits"): what an hour without a measured value still says.  Any error of a peel solution adds to the structure function, so
# D(1 km) of one subband WITHOUT its noise floor taken off is an upper bound on the ionosphere's own D(1 km).
LIMIT_CONFIDENCE = 0.95              # one-sided: the hour's own diffractive scale is at least the limit in this share of hours or more ...
LIMIT_SIGMAS = 1.645                 # ... with this many standard errors of ln D(1 km) (the widened jackknife); LIMIT_CALIBRATION
LIMIT_SLOPE = 2.0                    # no structure function grows faster than r^2, so this slope from D(1 km) = the bound to
#                                      1 rad^2 gives the smallest scale that the bound allows
LIMIT_MAX_D_RAD2 = 1.0               # a subband with a larger D gives no limit: its phases wrap (a wrapped difference is smaller
#                                      than the real one) or are noise
LIMIT_MIN_MINUTES = 30.0             # of snapshots: the shortest part of an hour whose limit holds for the r_diff of the FULL hour in at
#                                      least LIMIT_CONFIDENCE of the synthetic hours at every D(1 km) tested (LIMIT_CALIBRATION: 20 min 93% at
#                                      0.3 rad^2, 30 min 99%)
LIMIT_MAX_BOUND_RAD2 = 1.0           # a larger bound gives no limit: r_diff may then be below 1 km, where the smallest one would follow from
#                                      the shallowest slope.  Up to here the limit on r_diff holds (tested at 0.5 and 1 rad^2)
LIMIT_MIN_ELEVATION_DEG = 30.0       # the hour's limit comes from a source at or above this mean elevation, where the slant factor
#                                      squared is at most 3.2: the bound is on the vertical D and rests on that factor
LIMIT_CALIBRATION = {                # screens of known scale through _lower_limit (tests/calibrate_diffractive_scale_limit.py)
    'id': 'diffractive-scale lower limit, synthetic von Karman screens, 2026-12-25',
    'file': 'tests/fixtures/diffractive_scale_limit_calibration.json',
    'sha256': 'b681239d23b2cfa9d65748d97f78295db7370d675c4f7a7d1589c9f9eef87c68',
    # the share of hours with the noise of real hours in which the bound held for the D(1 km) EXPECTED of the turbulence (the email's)
    'held_expected_D1km': {'all': 0.93, 'at_0.1_to_0.5_rad2': 0.92, 'hours_of_30_minutes': 0.86},
    'found': ('the limit on r_diff holds for the hour\'s own r_diff in every hour that got one, which is larger than it by a factor '
              '1.5 with the noise of real hours (median; 5-95%: 1.1-3.3).  The bound on D(1 km) holds for the hour\'s own noise-free D(1 km) '
              'and for the expected D(1 km) of the screen that the hour samples in 100.0% and 97.8% of 2,521 hours with synthetic noise, '
              'and in 100.0% and 93.3% of 3,250 hours with the phases of 118 real hours as the noise (92% for screens of 0.1 to 0.5 rad^2; '
              'at 1 rad^2 only 36 of 472 hours get a limit, and the expected D(1 km) is above the bound in all of them).  From 20 / 30 / 40 / 50 '
              'minutes of an hour the limit holds for the r_diff of the full hour in 93.1 / 98.8 / 100 / 100% at 0.3 rad^2, the worst case')}
# LOW-BAND EXCESS (_low_band_excess): a diagnostic, it removes nothing and has no threshold
LOW_BAND_EXCESS_AT_M = 100.0         # the baseline bin whose median length is nearest this
LOW_BAND_EXCESS_LOW = ('18MHz', '23MHz', '27MHz', '32MHz')           # the median over these subbands ...
LOW_BAND_EXCESS_REFERENCE = ('36MHz', '41MHz', '46MHz', '50MHz')     # ... divided by the median over these
RULED.update({'diffractive_scale.' + k: _HEADLINE_RULING for k in (
    'SECOND_FIT_ABOVE_HZ', 'LOW_BAND_EXCESS_AT_M', 'LOW_BAND_EXCESS_LOW', 'LOW_BAND_EXCESS_REFERENCE')})
RULED['diffractive_scale.MAX_BAD_SUBBANDS'] = _GOOD_SUBBANDS_RULING
# Values whose origin is a calibration or a check on the archive and not a ruling: the design asks for a minimum "set on the synthetic
# screens", and for an hour without its outer antennas Gregg did not name a number either (tests/test_ruled_config.py pins both, with
# this origin)
CALIBRATED = {'diffractive_scale.REFIT_MIN_SUBBANDS': CENSORED_CALIBRATION['file'],
              'diffractive_scale.REFIT_MIN_SUBBANDS_NO_OUTER': GOOD_SUBBANDS_CHECK['file']}

# ---- implementation settings (not science thresholds; recorded in every product) ------------------------------------------------
EARTH_RADIUS_M = 6371.0e3
N_LOG_BINS = 20                      # bins between BIN_MIN_M and BIN_MAX_M (a factor 1.32 per bin)
N_ANGLE_BINS = 8                     # position-angle bins over 0-180 deg for the anisotropy fit
MIN_PAIRS_PER_BIN = 10               # a bin with fewer antenna pairs is not used
MIN_ANTENNA_FRACTION = 0.5           # an antenna enters a structure function when valid in >= half of the source's snapshots
POWER_ITERATIONS = 4                 # power iterations of the reference's hour coherence eigenvector
TIME_MATCH_TOLERANCE_S = 2.0         # snapshots of different subbands closer than this are the same snapshot (10.031 s apart)
TEC_GRID_HALF_RANGE_MTECU = 30.0     # grid search of the start values: dT in [-30, 30] milli-TECU ...
TEC_GRID_STEP_MTECU = 0.5            # ... in steps of 0.5 milli-TECU (0.2 rad at 20 MHz)
NEWTON_ITERATIONS = 25               # joint Gauss-Newton iterations per antenna and block
CURVATURE_FLOOR = 0.1                # cos(residual) floor in the von Mises curvature (keeps the Newton matrix positive)
DELAY_SCALE_NS = 1.0e-9              # the fit works in ns for the delay and milli-TECU for dT (conditioning)
TEC_SCALE = 1.0e-3                   # 1 milli-TECU in TECU
THIRD_ORDER_MIN_SUBBANDS = 4         # with the nu^-3 term: an antenna's valid subbands in a snapshot (2 per-snapshot terms + 2)
LIMIT_BESIDE_ABOVE_ERROR = 0.5       # a measured hour shows its lower limit too when the error of r_diff(60 MHz) exceeds this share of it
WINDOW_MAX_GAP_S = 600.0             # hours of a window follow each other: a gap longer than one 10-minute block ends the run
WINDOW_MIN_SUBBANDS = 5              # the window's fit of an hour mean has 3 values per antenna and hour (dT, delay, constant):
#                                      2 subbands more than values, as an hour's fit has for a snapshot (3 subbands for dT)
NO_HOUR_MEANS = 'the reduced product holds no hour means'
FIELD_ANGLE_REASON = ('no geomagnetic field model: IGRF is not installed in the pipeline environments and no coefficients are '
                      'vendored; the projected field angle is left empty')

PEEL_NAME_RE = re.compile(r'^(?P<band>\d{2}MHz)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<lst>\d{2}h)_(?P<stage>[a-z]+)\.npz$')
REQUIRED_KEYS = ('gains', 'elevation_deg', 'solved', 'accepted', 'converged', 'niters', 'source_indices', 'source_names',
                 'antenna_indices', 'frequencies_hz', 'times_mjd_seconds', 'jones_order', 'metadata_json')
JONES_ORDER = ['xx', 'xy', 'yx', 'yy']
GAIN_AXES = ['source', 'jones', 'antenna', 'frequency', 'time']
MJD_UNIX_OFFSET_S = 40587.0 * 86400.0
TARGETS = {'reduced': 'diffscaleReduced', 'record': 'diffscale', 'sources': 'diffscaleSources', 'dr': 'diffscaleDr',
           'plot': 'diffscalePlot', 'night': 'diffscaleNight', 'windows': 'diffscaleWindows'}
# What the products.build_name fields mean in these names (product_name); recorded in each hour record
NAME_FIELDS = {'scope': 'the subband of a reduced band-hour; Full for the hour products (all subbands combined)',
               'stokes': 'I: both polarizations used (the whole Jones matrix)',
               'cadence': 'snap for the reduced band-hour (one phasor per snapshot); deep for the hour products (one hour)',
               'taper': 'NoTaper: no taper applied',
               'robust': 'Robust+0.0 is a placeholder the grammar requires: no imaging weights are involved'}


class DiffScaleRefusal(RuntimeError):
    """A content check failed: nothing is written for the band-hour or hour concerned."""


class NightsRefused(DiffScaleRefusal):
    """Raised by ``run`` and ``refit`` at their END, after every night was handled, when one or more nights were refused
    their table and 6-hour windows (the night's gate, night_records, which refuses with a DiffScaleRefusal before anything
    of the night's table and windows is written).  Nothing of those nights' tables and windows was written; the other
    nights have theirs, and every hour the call fitted has its products.  ``nights``: the refused nights, [{date, reason}],
    each reason naming the records; ``refusals``: the number the call would have returned (band-hours and hours refused)."""

    def __init__(self, msg, nights, refusals):
        super().__init__(msg)
        self.nights, self.refusals = nights, refusals


def _refuse(msg):
    raise DiffScaleRefusal(msg)


def _settings(fit=False):
    """Every value the products depend on, recorded in each product (fit=True: the fit's products, with the fit's own
    settings; the reduced product records the list it has had since 1.0, less the 150 MHz that no reduction ever used)."""
    names = list(_DESIGN_VALUES) + [
        'EARTH_RADIUS_M', 'N_LOG_BINS', 'N_ANGLE_BINS', 'MIN_PAIRS_PER_BIN', 'MIN_ANTENNA_FRACTION', 'POWER_ITERATIONS',
        'TIME_MATCH_TOLERANCE_S', 'TEC_GRID_HALF_RANGE_MTECU', 'TEC_GRID_STEP_MTECU', 'NEWTON_ITERATIONS', 'CURVATURE_FLOOR']
    if fit:
        names += ['QUOTED_FREQS_HZ', 'THIRD_ORDER_MIN_SUBBANDS', 'SECOND_FIT_ABOVE_HZ', 'JACKKNIFE_WIDENING_D1KM', 'JACKKNIFE_WIDENING_BETA',
                  'JACKKNIFE_WIDENING_RDIFF_60MHZ', 'JACKKNIFE_WIDENING_RDIFF_QUOTED', 'JACKKNIFE_CALIBRATION',
                  'WINDOW_HOURS', 'WINDOW_MAX_GAP_S', 'WINDOW_MIN_SUBBANDS', 'REFIT_MIN_SUBBANDS', 'CENSORED_CALIBRATION',
                  'MAX_BAD_SUBBANDS', 'REFIT_MIN_SUBBANDS_NO_OUTER', 'GOOD_SUBBANDS_CHECK', 'LIMIT_BESIDE_ABOVE_ERROR',
                  'LOW_BAND_EXCESS_AT_M', 'LOW_BAND_EXCESS_LOW', 'LOW_BAND_EXCESS_REFERENCE', 'LIMIT_CONFIDENCE', 'LIMIT_SIGMAS',
                  'LIMIT_SLOPE', 'LIMIT_MAX_D_RAD2', 'LIMIT_MIN_MINUTES', 'LIMIT_MAX_BOUND_RAD2', 'LIMIT_MIN_ELEVATION_DEG', 'LIMIT_CALIBRATION']
    g = globals()
    return {n: g[n] for n in names}


def _code_version(fit=False):
    try:
        from exopipe.common import config as cfg
        tag = cfg.PIPELINE_GITTAG
    except Exception as e:                                  # pragma: no cover - the package always has it
        tag = f'unknown ({e.__class__.__name__})'
    return {'step_version': STEP_VERSION if fit else REDUCE_STEP_VERSION, 'pipeline_gittag': tag}


def _utcnow():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _mjds_to_iso(t):
    return time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(float(t) - MJD_UNIX_OFFSET_S)) + ('%.3f' % (float(t) % 1.0))[1:] + 'Z'


def _epoch_token(t_mjd_s):
    return time.strftime('%Y%m%dT%H%M%S', time.gmtime(math.floor(float(t_mjd_s) - MJD_UNIX_OFFSET_S)))


# =================================================================================================================================
# names
# =================================================================================================================================
def product_name(kind, scope, lst=None, epoch=None, ext='.npz', date=None, n_hours=None):
    """The product's name from products.build_name (the Phase 3 grammar, which is shared with production and has no form for a
    non-image product).  The fields are chosen to say what this product is:
      target  the product kind (TARGETS: diffscaleReduced, diffscale, diffscaleSources, diffscaleDr, diffscalePlot,
              diffscaleNight);
      scope   the subband of a reduced band-hour; Full for the hour's products, which combine the subbands;
      stokes  I: the reduction uses both polarizations (the whole Jones matrix), not one;
      cadence snap for the reduced band-hour (one phasor per snapshot); deep for the hour's products (one value per hour,
              the grammar's one-hour cadence);
      taper   NoTaper: no taper is applied;
      robust  the grammar requires a value and has no "not applicable" form; Robust+0.0 is that required placeholder (the
              peel solutions involve no imaging weights).  Extending the grammar would change the name rules production
              shares, so the placeholder is documented here and in the record ('name_fields').
    The night table and the night's 6-hour-window record use the 'allsky' token (all LST hours of a night) with the date and
    the number of hours.  The name must round-trip through parse_name (checked here)."""
    from exopipe.common import products
    common = dict(stokes='I', cadence='snap' if kind == 'reduced' else 'deep', taper='NoTaper', robust=0.0,
                  target=TARGETS[kind], ext=ext)
    if kind in ('night', 'windows'):
        d = str(date).replace('-', '')
        name = products.build_name(scope='Full', lst='allsky', date_start=d, date_end=d, n_epochs=int(n_hours), **common)
    else:
        name = products.build_name(scope=scope, lst=lst, epoch=epoch, **common)
    parsed = products.parse_name(name[:-len(ext)] + '.fits')
    if products.build_name(**dict(parsed, ext=ext)) != name:
        _refuse(f'product name {name} does not round-trip through products.parse_name')
    return name


# =================================================================================================================================
# input: one sky peel-solution file
# =================================================================================================================================
def _sha256(b):
    return hashlib.sha256(b).hexdigest()


def _read_bytes(path):
    """The file's bytes in ordinary reads (never a memory map, R-GREGG-20261117-NO-MMAP-OF-LUSTRE-FILES-READ-OR-WRITE)."""
    with open(path, 'rb') as f:
        return f.read()


def check_subband_frequencies(band, freqs, where):
    """Channel frequencies come from the file; every one must lie inside the band's cfg.SUBBAND_FREQ_HZ edges."""
    from exopipe.common import config as cfg
    if band not in cfg.SUBBAND_FREQ_HZ:
        _refuse(f'{where}: band {band!r} is not a subband of cfg.SUBBAND_FREQ_HZ')
    lo, hi = cfg.SUBBAND_FREQ_HZ[band]['lo'], cfg.SUBBAND_FREQ_HZ[band]['hi']
    f = np.asarray(freqs, dtype=float)
    if f.ndim != 1 or f.size < 1 or not np.all(np.isfinite(f)):
        _refuse(f'{where}: channel frequencies are not a finite 1-D list')
    if f.size > 1 and not np.all(np.diff(f) > 0):
        _refuse(f'{where}: channel frequencies are not strictly increasing')
    if f.min() < lo or f.max() > hi:
        _refuse(f'{where}: channels {f.min() / 1e6:.4f}-{f.max() / 1e6:.4f} MHz lie outside the {band} edges '
                f'{lo / 1e6:.4f}-{hi / 1e6:.4f} MHz (cfg.SUBBAND_FREQ_HZ)')
    return lo, hi


def lst_hour_start(t_mjd_s, lst, date, where):
    """The start (Unix s) of the LST hour that holds the snapshots.  Refuses when their median lies outside the hour: a file
    under the name of another hour."""
    from exopipe.common import exclusions
    mid, hour = np.median(t_mjd_s) - MJD_UNIX_OFFSET_S, exclusions.SIDEREAL_HOUR_UTC_S
    try:
        start = min(exclusions.lst_hour_starts(lst, date), key=lambda s: abs(s + hour / 2 - mid))
    except ValueError as e:
        _refuse(f'{where}: {e}')
    if not 0 <= mid - start <= hour:
        _refuse(f'{where}: the snapshots (median {_mjds_to_iso(np.median(t_mjd_s))}) are not in LST {lst} of {date}')
    return start


def read_peel_file(path):
    """One sky peel-solution file (schema 2), with its sha256, after the content checks.  Refuses (DiffScaleRefusal) on any
    failed check."""
    base = os.path.basename(path)
    m = PEEL_NAME_RE.match(base)
    if not m:
        _refuse(f'{path}: not a peel-solution file name <band>_<date>_<LST>_<pass>.npz')
    if m.group('stage') != 'sky':
        _refuse(f'{path}: pass {m.group("stage")!r}; only the sky pass is read (the RFI pass is excluded by design)')
    if not re.match(r'^\d{2}h$', m.group('lst')) or int(m.group('lst')[:2]) > 23:
        _refuse(f'{path}: LST {m.group("lst")!r} is not an hour 00h-23h')
    try:
        raw = _read_bytes(path)
    except OSError as e:
        _refuse(f'{path}: unreadable ({e})')
    sha, size = _sha256(raw), len(raw)
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            missing = [k for k in REQUIRED_KEYS if k not in z.files]
            if missing:
                _refuse(f'{path}: missing arrays {missing}')
            d = {k: z[k] for k in REQUIRED_KEYS}
    except DiffScaleRefusal:
        raise
    except Exception as e:
        _refuse(f'{path}: not a readable npz ({e.__class__.__name__}: {e})')
    del raw
    try:
        meta = json.loads(str(d['metadata_json']))
    except Exception as e:
        _refuse(f'{path}: metadata_json is not JSON ({e})')
    if meta.get('schema_version') != 2:
        _refuse(f'{path}: schema_version {meta.get("schema_version")!r}, expected 2')
    if meta.get('stage') != 'sky':
        _refuse(f'{path}: metadata stage {meta.get("stage")!r}, expected sky')
    if meta.get('band') != m.group('band') or meta.get('date') != m.group('date'):
        _refuse(f'{path}: name says {m.group("band")} {m.group("date")}, metadata says {meta.get("band")} {meta.get("date")}')
    if list(meta.get('gain_axes', GAIN_AXES)) != GAIN_AXES:
        _refuse(f'{path}: gain_axes {meta.get("gain_axes")}, expected {GAIN_AXES}')
    g = d['gains']
    if g.ndim != 5 or g.dtype != np.complex64:
        _refuse(f'{path}: gains {g.dtype} {g.shape}, expected complex64 (source, jones, antenna, channel, time)')
    S, J, A, C, T = g.shape
    if J != 4 or [str(x) for x in d['jones_order']] != JONES_ORDER:
        _refuse(f'{path}: Jones axis {J} {list(d["jones_order"])}, expected {JONES_ORDER}')
    if S < 1 or A < 3 or C < 1 or T < 2:
        _refuse(f'{path}: gains shape {g.shape} too small (sources >= 1, antennas >= 3, channels >= 1, snapshots >= 2)')
    for k in ('elevation_deg', 'solved', 'accepted', 'converged', 'niters'):
        if d[k].shape != (S, T):
            _refuse(f'{path}: {k} shape {d[k].shape}, expected {(S, T)}')
    for k in ('source_indices', 'source_names'):
        if d[k].shape != (S,):
            _refuse(f'{path}: {k} shape {d[k].shape}, expected {(S,)}')
    names = [str(x) for x in d['source_names']]
    if len(set(names)) != S:
        _refuse(f'{path}: duplicate source names {names}')
    ai = d['antenna_indices']
    if ai.shape != (A,) or ai.dtype.kind not in 'iu' or np.any(ai < 0) or len(np.unique(ai)) != A:
        _refuse(f'{path}: antenna_indices must be {A} distinct non-negative integers')
    t = np.asarray(d['times_mjd_seconds'], dtype=float)
    if t.shape != (T,) or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
        _refuse(f'{path}: times_mjd_seconds must be {T} finite, strictly increasing values')
    lst_hour_start(t, m.group('lst'), m.group('date'), path)
    if 'n_ms' in meta and int(meta['n_ms']) != T:
        _refuse(f'{path}: metadata n_ms {meta["n_ms"]} but {T} snapshots')
    if d['solved'].dtype != bool or d['converged'].dtype != bool or d['accepted'].dtype != bool:
        _refuse(f'{path}: solved/accepted/converged must be boolean')
    if d['frequencies_hz'].shape != (C,):
        _refuse(f'{path}: {d["frequencies_hz"].shape} channel frequencies for {C} gain channels')
    check_subband_frequencies(m.group('band'), d['frequencies_hz'], path)
    el = np.asarray(d['elevation_deg'], dtype=float)
    if np.any(d['solved'] & ~(np.isfinite(el) & (el >= -1.0) & (el <= 90.0))):
        _refuse(f'{path}: a solved snapshot has no elevation in -1..90 deg')
    for s in range(S):                                       # a solved snapshot carries finite gains (unpeeled ones are NaN)
        bad = d['solved'][s] & ~np.isfinite(g[s]).all(axis=(0, 1, 2))
        if bad.any():
            _refuse(f'{path}: source {names[s]} has non-finite gains in {int(bad.sum())} snapshots marked solved')
    return dict(path=os.path.abspath(path), sha256=sha, size_bytes=size, band=m.group('band'), date=m.group('date'),
                lst=m.group('lst'), meta=meta, gains=g, elevation_deg=np.asarray(d['elevation_deg'], dtype=float),
                solved=d['solved'], accepted=d['accepted'], converged=d['converged'], niters=d['niters'],
                source_indices=d['source_indices'], source_names=names, antenna_indices=ai,
                frequencies_hz=np.asarray(d['frequencies_hz'], dtype=float), times_mjd_seconds=t)


# =================================================================================================================================
# antenna positions
# =================================================================================================================================
def itrf_to_enu(xyz):
    """ITRF (ECEF, m) -> local east, north, up (m) about the array centroid (WGS84 geodetic latitude)."""
    xyz = np.asarray(xyz, dtype=float)
    c = xyz.mean(axis=0)
    a, f = 6378137.0, 1.0 / 298.257223563
    e2 = f * (2 - f)
    lon = math.atan2(c[1], c[0])
    p = math.hypot(c[0], c[1])
    lat = math.atan2(c[2], p * (1 - e2))
    for _ in range(6):
        n = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        lat = math.atan2(c[2] + e2 * n * math.sin(lat), p)
    d = xyz - c
    sl, cl, sp, cp = math.sin(lon), math.cos(lon), math.sin(lat), math.cos(lat)
    e = -sl * d[:, 0] + cl * d[:, 1]
    nn = -sp * cl * d[:, 0] - sp * sl * d[:, 1] + cp * d[:, 2]
    u = cp * cl * d[:, 0] + cp * sl * d[:, 1] + sp * d[:, 2]
    return np.stack([e, nn, u], axis=1), {'lat_deg': math.degrees(lat), 'lon_deg': math.degrees(lon)}


def positions_from_bandpass_table(bp_table):
    """{index: (x, y, z)} ITRF meters from the bandpass table's ANTENNA subtable (casacore, read only; casacore reads tables, it
    maps them only when its tsm option says so).  Refuses when casacore is not importable or the subtable is unusable."""
    try:
        from casacore.tables import table
    except ImportError:
        _refuse('casacore is not importable here: give the antenna positions with --positions FILE')
    sub = os.path.join(str(bp_table), 'ANTENNA')
    if not os.path.isdir(sub):
        _refuse(f'bandpass table ANTENNA subtable not found: {sub} (give --positions FILE)')
    try:
        t = table(sub, ack=False, readonly=True)
    except Exception as e:                                  # casacore raises RuntimeError on an unreadable table
        _refuse(f'{sub}: casacore cannot open the ANTENNA subtable ({e.__class__.__name__}: {e}); give --positions FILE')
    try:
        pos = np.asarray(t.getcol('POSITION'), dtype=float)
        kw = t.getcolkeywords('POSITION')
        flag = np.asarray(t.getcol('FLAG_ROW'), dtype=bool) if 'FLAG_ROW' in t.colnames() else None
    except Exception as e:
        _refuse(f'{sub}: casacore cannot read POSITION ({e.__class__.__name__}: {e}); give --positions FILE')
    finally:
        t.close()
    ref = (kw.get('MEASINFO') or {}).get('Ref', '')
    units = kw.get('QuantumUnits') or []
    if str(ref).upper() not in ('ITRF',) or any(str(u) != 'm' for u in units):
        _refuse(f'{sub}: POSITION is {ref} {units}, expected ITRF in m')
    if pos.ndim != 2 or pos.shape[1] != 3:
        _refuse(f'{sub}: POSITION shape {pos.shape}')
    return {'xyz': {i: tuple(pos[i]) for i in range(pos.shape[0])}, 'frame': 'itrf', 'source': f'casacore:{sub}',
            'n_rows': int(pos.shape[0]), 'flag_row': None if flag is None else int(flag.sum())}


def positions_from_file(path):
    """{index: (x, y, z)} from a plain CSV: header index,x_m,y_m,z_m (ITRF) or index,east_m,north_m,up_m (local); '#' lines are
    comments.  Refuses on duplicates, non-finite values or an unknown header."""
    try:
        lines = [ln for ln in open(path, encoding='utf-8').read().splitlines() if ln.strip() and not ln.lstrip().startswith('#')]
    except OSError as e:
        _refuse(f'positions file {path}: unreadable ({e})')
    if not lines:
        _refuse(f'positions file {path}: empty')
    rows = list(csv.reader(lines))
    head = [h.strip().lower() for h in rows[0]]
    if head == ['index', 'x_m', 'y_m', 'z_m']:
        frame = 'itrf'
    elif head == ['index', 'east_m', 'north_m', 'up_m']:
        frame = 'enu'
    else:
        _refuse(f'positions file {path}: header {rows[0]}, expected index,x_m,y_m,z_m or index,east_m,north_m,up_m')
    out = {}
    for r in rows[1:]:
        try:
            i, x, y, z = int(r[0]), float(r[1]), float(r[2]), float(r[3])
        except (ValueError, IndexError):
            _refuse(f'positions file {path}: bad row {r}')
        if i in out:
            _refuse(f'positions file {path}: antenna index {i} given twice')
        if not all(np.isfinite([x, y, z])):
            _refuse(f'positions file {path}: antenna {i} has a non-finite position')
        out[i] = (x, y, z)
    return {'xyz': out, 'frame': frame, 'source': f'file:{os.path.abspath(path)}', 'n_rows': len(out), 'flag_row': None}


def antenna_enu(positions, antenna_indices, where):
    """(A, 3) east/north/up positions (m) of the file's antennas, plus provenance; refuses when an index has no position."""
    xyz = positions['xyz']
    miss = [int(i) for i in antenna_indices if int(i) not in xyz]
    if miss:
        _refuse(f'{where}: antenna indices {miss[:10]}{"..." if len(miss) > 10 else ""} not in the positions '
                f'({positions["source"]}, {positions["n_rows"]} rows)')
    p = np.array([xyz[int(i)] for i in antenna_indices], dtype=float)
    if not np.all(np.isfinite(p)):
        _refuse(f'{where}: non-finite antenna positions')
    if positions['frame'] == 'itrf':
        if np.any(np.linalg.norm(p, axis=1) < 6.0e6):
            _refuse(f'{where}: ITRF positions are not near the Earth surface ({positions["source"]})')
        enu, ref = itrf_to_enu(p)
    else:
        enu, ref = p - p.mean(axis=0), {'lat_deg': None, 'lon_deg': None}
    span = np.ptp(enu[:, :2], axis=0)
    if np.max(span) <= 0:
        _refuse(f'{where}: all antennas at one position')
    prov = {'source': positions['source'], 'frame': positions['frame'], 'n_rows': positions['n_rows'],
            'flag_row_count': positions['flag_row'], 'reference_point': ref,
            'positions_sha256': _sha256(np.ascontiguousarray(p).tobytes())}
    return enu, prov


# =================================================================================================================================
# step 1: reduction of one band-hour
# =================================================================================================================================
def reduce_gains(gains, solved, n_power=POWER_ITERATIONS):
    """gains (S, 4, A, C, T) complex, solved (S, T) bool -> the reduced arrays (module docstring, step 1):
    phasor (S, A, T) complex64, the channel-averaged phasor turned by its hour mean in each channel (modulus = coherence, 0
    where nothing is valid); n_valid (S, A, T) uint8, the valid channels; xy_var (S, A) float32, the variance (rad^2) of the
    hour-mean-subtracted XX - YY phase; xy_n (S, A) int32, its snapshot count; chan_weight (S, C) float64, the valid
    (antenna, snapshot) count per channel; ref_antenna (S, C) int32, the start antenna of the power iteration;
    hour_mean_phasor (S, C, A) complex64 (reduced schema 2): per source, channel and antenna the mean over the hour's valid
    snapshots of the unit phasor tr(G_a R^H) / |tr(G_a R^H)|, i.e. the hour mean that the phasor array has had removed
    (its phase is the antenna's hour-mean phase against the hour's reference R, its modulus the coherence over the hour, 0
    where the antenna has no valid snapshot in that channel).  The 6-hour window needs it: differences of these means
    between hours are the hour-to-hour changes of each antenna's mean phase, which the phasor array no longer holds."""
    S, J, A, C, T = gains.shape
    out = dict(phasor=np.zeros((S, A, T), np.complex64), n_valid=np.zeros((S, A, T), np.uint8),
               xy_var=np.full((S, A), np.nan, np.float32), xy_n=np.zeros((S, A), np.int32),
               chan_weight=np.zeros((S, C), float), ref_antenna=np.full((S, C), -1, np.int32),
               hour_mean_phasor=np.zeros((S, C, A), np.complex64))
    for s in range(S):
        sol = np.asarray(solved[s], bool)
        if not sol.any():
            continue
        # (channel, antenna, Jones, snapshot), complex128: one pass over the source's gains
        M = np.ascontiguousarray(gains[s].transpose(2, 1, 0, 3), dtype=np.complex128)
        with np.errstate(invalid='ignore'):
            valid = (np.isfinite(M).all(axis=2) & ~((M[:, :, 0] == 1) & (M[:, :, 1] == 0) & (M[:, :, 2] == 0)
                                                    & (M[:, :, 3] == 1)) & sol[None, None, :])       # (C, A, T)
        Mt = M.transpose(0, 1, 3, 2)                                                  # a view (C, A, T, J)
        Mt[~valid] = 0
        fl = M.view(np.float64)                                                       # (C, A, J, 2T): re, im interleaved
        nrm2 = np.einsum('cajt,cajt->cat', fl, fl).reshape(C, A, T, 2).sum(axis=3)    # Frobenius norm squared
        valid &= nrm2 > 0
        if not valid.any():
            continue
        M *= np.divide(1.0, np.sqrt(nrm2), out=np.zeros_like(nrm2), where=valid)[:, :, None, :]
        del nrm2, fl, Mt
        Mf = M.reshape(C, A, J * T)                                                   # Mf[c, a, j*T + t] = G_j,a(c, t)
        cnt = valid.sum(axis=2)                                                       # (C, A)
        ref = np.argmax(cnt, axis=1)                                                  # covariant start: same flags, same antenna
        out['ref_antenna'][s] = ref
        z = np.zeros((C, A), np.complex128)
        z[np.arange(C), ref] = 1.0
        for _ in range(n_power):
            y = np.matmul(z.conj()[:, None, :], Mf)[:, 0, :].conj()                  # M^H z
            z = np.matmul(Mf, y[:, :, None])[:, :, 0]                                 # M M^H z
            nz = np.linalg.norm(z, axis=1, keepdims=True)
            z = z / np.where(nz > 0, nz, 1.0)
        y = np.matmul(z.conj()[:, None, :], Mf)[:, 0, :].conj().reshape(C, J, T)    # = conj(R), R = sum_b conj(z_b) G_b
        res = {}
        for key, pk in (('all', np.einsum('cajt,cjt->cat', M, y)), ('xx', M[:, :, 0, :] * y[:, None, 0, :]),
                        ('yy', M[:, :, 3, :] * y[:, None, 3, :])):                    # tr(G_a R^H) and its XX, YY terms
            ak = np.abs(pk)
            vk = valid & (ak > 0)
            u = np.divide(pk, ak, out=np.zeros_like(pk), where=vk)
            mm = u.sum(axis=2)                                                        # per (channel, antenna) hour mean
            if key == 'all':                                                          # kept (schema 2); nothing else changes
                nk = vk.sum(axis=2)
                out['hour_mean_phasor'][s] = np.divide(mm, nk, out=np.zeros_like(mm), where=nk > 0).astype(np.complex64)
            am = np.abs(mm)
            vk &= (am > 0)[:, :, None]
            u *= np.divide(mm.conj(), am, out=np.zeros_like(mm), where=am > 0)[:, :, None]
            u[~vk] = 0
            res[key] = (u.sum(axis=0) / C, vk)
        del M, Mf
        P, vk = res['all']
        out['phasor'][s] = P.astype(np.complex64)
        out['n_valid'][s] = np.minimum(vk.sum(axis=0), 255).astype(np.uint8)
        out['chan_weight'][s] = vk.sum(axis=(1, 2))
        pxx, pyy = res['xx'][0], res['yy'][0]
        dxy = pxx * np.conj(pyy)
        ok = (np.abs(pxx) > 0) & (np.abs(pyy) > 0)
        for a in range(A):
            sel = ok[a]
            if sel.sum() >= 2:
                dm = dxy[a, sel]
                ph = np.angle(dm * np.conj(dm.sum() / abs(dm.sum()))) if abs(dm.sum()) > 0 else np.angle(dm)
                out['xy_var'][s, a] = float(np.mean(ph ** 2))
                out['xy_n'][s, a] = int(sel.sum())
    return out


def frequency_terms(freqs, chan_weight):
    """Per source: the channel-weighted <nu> (Hz), <1/nu> (1/Hz) and <1/nu^3> (1/Hz^3) of the channel-averaged phasor."""
    f = np.asarray(freqs, float)
    w = np.asarray(chan_weight, float)
    tot = w.sum(axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = (w * f).sum(axis=-1) / tot
        inv1 = (w / f).sum(axis=-1) / tot
        inv3 = (w / f ** 3).sum(axis=-1) / tot
    return mean, inv1, inv3


def resolve_positions(pf_meta, positions_file=None):
    """The positions an input uses: --positions FILE when given, else the ANTENNA subtable of its bandpass table."""
    if positions_file:
        return positions_from_file(positions_file)
    bp = pf_meta.get('bp_table')
    if not bp:
        _refuse('metadata_json names no bp_table: give --positions FILE')
    return positions_from_bandpass_table(bp)


def _npz_bytes(arrays, name):
    """The compressed npz of ``arrays`` as bytes, re-read and compared with the arrays before it is used."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    raw = buf.getvalue()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if sorted(z.files) != sorted(arrays):
            _refuse(f'{name}: re-read keys differ')
        for k, v in arrays.items():
            if not np.array_equal(z[k], np.asarray(v), equal_nan=(np.asarray(v).dtype.kind in 'fc')):
                _refuse(f'{name}: re-read array {k} differs from what was written')
    return raw


def _write_bytes_into(tmp, raw, dst):
    """Write ``raw`` to the temporary file ``tmp`` (inside a placement block) and compare the re-read bytes."""
    with open(tmp, 'wb') as f:
        f.write(raw)
    if _read_bytes(tmp) != raw:
        _refuse(f'{dst}: re-read differs from what was written')


def place_together(files):
    """Place {destination: bytes} together (placement.atomic_many): every file written and re-read first, then renamed; a
    refusal places none of them."""
    from exopipe.phase3.core import placement
    for d in files:
        os.makedirs(os.path.dirname(d) or '.', exist_ok=True)
    with placement.atomic_many(list(files)) as tmps:
        for d, raw in files.items():
            _write_bytes_into(tmps[d], raw, d)
    return list(files)


def reduce_file(path, out_dir, positions_file=None, positions_cache=None):
    """Reduce one sky peel-solution file into out_dir.  Returns (output path, summary).  Refuses (writes nothing) on any failed
    content check."""
    dst, raw, summary = reduce_in_memory(path, out_dir, positions_file, positions_cache)
    place_together({dst: raw})
    return dst, summary


def _reduce_worker(path, out_dir, positions_file):
    return reduce_in_memory(path, out_dir, positions_file)


def reduce_in_memory(path, out_dir, positions_file=None, positions_cache=None):
    """Reduce one sky peel-solution file; nothing is written.  Returns (destination path in out_dir, the product's npz bytes,
    summary).  Refuses on any failed content check."""
    t0 = time.time()
    pf = read_peel_file(path)
    t_read = time.time() - t0
    dst, raw, summary = reduce_opened(pf, out_dir, positions_file, positions_cache)
    summary.update(read_s=round(t_read, 2), total_s=round(time.time() - t0, 2))
    return dst, raw, summary


def reduce_opened(pf, out_dir, positions_file=None, positions_cache=None):
    """``reduce_in_memory`` of a solution file already read (``pf`` = ``read_peel_file``): one read of a 0.6 GB file then
    serves this reduction and the per-antenna beam response (exopipe/phase1/beam_response.py ``reduce_opened``).  Nothing is
    written.  Returns (destination path in out_dir, the product's npz bytes, summary)."""
    path = pf['path']
    key = positions_file or pf['meta'].get('bp_table')
    if positions_cache is not None and key in positions_cache:
        positions = positions_cache[key]
    else:
        positions = resolve_positions(pf['meta'], positions_file)
        if positions_cache is not None:
            positions_cache[key] = positions
    enu, pos_prov = antenna_enu(positions, pf['antenna_indices'], path)
    red = reduce_gains(pf['gains'], pf['solved'])
    fmean, inv1, inv3 = frequency_terms(pf['frequencies_hz'], red['chan_weight'])
    t = pf['times_mjd_seconds']
    dt = float(np.median(np.diff(t)))
    epoch = _epoch_token(t[0] - dt / 2.0)
    name = product_name('reduced', pf['band'], lst=pf['lst'], epoch=epoch, ext='.npz')
    prov = {'product': 'diffractive-scale reduced band-hour', 'schema': REDUCED_SCHEMA, 'created_utc': _utcnow(),
            'code': _code_version(), 'settings': _settings(),
            'input': {'path': pf['path'], 'sha256': pf['sha256'], 'size_bytes': pf['size_bytes'], 'band': pf['band'],
                      'date': pf['date'], 'lst': pf['lst']},
            'peel_metadata': pf['meta'], 'bandpass_table': pf['meta'].get('bp_table'), 'xy_table': pf['meta'].get('xy_table'),
            'peel_settings': pf['meta'].get('peel'), 'antenna_positions': pos_prov,
            'time_convention': 'times_mjd_seconds are the MS TIME of each snapshot (the integration midpoint by the '
                               'MeasurementSet convention); the name carries the first snapshot minus half the spacing'}
    arrays = dict(phasor=red['phasor'], n_valid=red['n_valid'], xy_var=red['xy_var'], xy_n=red['xy_n'],
                  chan_weight=red['chan_weight'], ref_antenna=red['ref_antenna'], hour_mean_phasor=red['hour_mean_phasor'],
                  freq_mean_hz=fmean, inv_freq_mean=inv1,
                  inv_freq3_mean=inv3, frequencies_hz=pf['frequencies_hz'], n_channels=np.int64(len(pf['frequencies_hz'])),
                  times_mjd_seconds=t, elevation_deg=pf['elevation_deg'], solved=pf['solved'], accepted=pf['accepted'],
                  converged=pf['converged'], niters=pf['niters'].astype(np.int16), source_names=np.array(pf['source_names']),
                  source_indices=pf['source_indices'], antenna_indices=pf['antenna_indices'], positions_enu_m=enu,
                  band=np.array(pf['band']), date=np.array(pf['date']), lst=np.array(pf['lst']),
                  provenance_json=np.array(json.dumps(prov, default=str)))
    dst = os.path.join(out_dir, name)
    raw = _npz_bytes(arrays, dst)
    summary = {'output': dst, 'input': pf['path'], 'band': pf['band'], 'date': pf['date'], 'lst': pf['lst'],
               'sources': pf['source_names'], 'snapshots': int(len(t))}
    return dst, raw, summary


# =================================================================================================================================
# step 2: the hour
# =================================================================================================================================
def read_reduced(path, raw=None):
    """One reduced product, with its sha256 and content checks.  ``raw``: the product's bytes when it is not yet on disk
    (``run`` places the reduced products with the hour's products, after the fit)."""
    if raw is None:
        raw = _read_bytes(path)
    sha = _sha256(raw)
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
    except Exception as e:
        _refuse(f'{path}: not a readable npz ({e})')
    need = ('phasor', 'n_valid', 'xy_var', 'xy_n', 'chan_weight', 'freq_mean_hz', 'inv_freq_mean', 'inv_freq3_mean',
            'frequencies_hz', 'times_mjd_seconds', 'elevation_deg', 'solved', 'converged', 'source_names', 'antenna_indices',
            'positions_enu_m', 'band', 'date', 'lst', 'provenance_json')
    miss = [k for k in need if k not in d]
    if miss:
        _refuse(f'{path}: not a diffractive-scale reduced product (missing {miss})')
    try:
        prov = json.loads(str(d['provenance_json']))
    except ValueError as e:
        _refuse(f'{path}: provenance_json is not JSON ({e})')
    if not isinstance(prov, dict) or prov.get('schema') not in REDUCED_SCHEMAS_READ:
        _refuse(f'{path}: reduced schema {prov.get("schema") if isinstance(prov, dict) else prov!r}, expected one of '
                f'{REDUCED_SCHEMAS_READ}')
    S, A, T = d['phasor'].shape
    if prov['schema'] >= 2:                               # schema 1 has no hour means (the 6-hour value is not available)
        hm = d.get('hour_mean_phasor')
        if hm is None or hm.shape != (S, len(d['frequencies_hz']), A) or hm.dtype != np.complex64:
            _refuse(f'{path}: schema {prov["schema"]} without a (source, channel, antenna) complex64 hour_mean_phasor')
    else:
        d.pop('hour_mean_phasor', None)
    for k, shp in (('n_valid', (S, A, T)), ('elevation_deg', (S, T)), ('solved', (S, T)), ('converged', (S, T)),
                   ('xy_var', (S, A)), ('source_names', (S,)), ('antenna_indices', (A,)), ('positions_enu_m', (A, 3)),
                   ('times_mjd_seconds', (T,)), ('freq_mean_hz', (S,))):
        if d[k].shape != shp:
            _refuse(f'{path}: {k} shape {d[k].shape}, expected {shp}')
    band = str(d['band'])
    check_subband_frequencies(band, d['frequencies_hz'], path)
    return dict(path=os.path.abspath(path), sha256=sha, band=band, date=str(d['date']), lst=str(d['lst']), prov=prov,
                schema=prov['schema'], arrays=d, names=[str(x) for x in d['source_names']])


def time_grid(time_lists):
    """Common snapshot grid of the subbands: times closer than TIME_MATCH_TOLERANCE_S are one snapshot.  Returns (grid times,
    [index into the grid for each list]); refuses when two snapshots of one subband fall on one grid point."""
    allt = np.sort(np.concatenate(time_lists))
    groups = [[allt[0]]]
    for x in allt[1:]:
        if x - groups[-1][-1] <= TIME_MATCH_TOLERANCE_S:
            groups[-1].append(x)
        else:
            groups.append([x])
    grid = np.array([np.mean(g) for g in groups])
    idx = []
    for tl in time_lists:
        k = np.clip(np.searchsorted(grid, tl), 0, len(grid) - 1)
        km = np.clip(k - 1, 0, len(grid) - 1)
        k = np.where(np.abs(grid[km] - tl) < np.abs(grid[k] - tl), km, k)
        if np.any(np.abs(grid[k] - tl) > TIME_MATCH_TOLERANCE_S) or len(np.unique(k)) != len(k):
            _refuse('snapshot times of a subband do not map one-to-one onto the hour grid')
        idx.append(k)
    return grid, idx


def block_index(grid_mjd_s, lst, date):
    """Phase 2's 10-minute slot (0-5) of each snapshot (exclusions.interval_slots); a snapshot outside every slot of the hour goes
    to the nearest slot.  Returns (block per snapshot, number outside, slot provenance)."""
    from exopipe.common import exclusions
    unix = np.asarray(grid_mjd_s) - MJD_UNIX_OFFSET_S
    slots = exclusions.interval_slots(lst, date)
    if not slots:
        _refuse(f'no 10-minute slots for LST {lst} on {date}')
    # the hour start nearest the data
    starts = sorted({s[1] - (s[0] - 1) * exclusions.SLOT_S for s in slots})
    t0 = min(starts, key=lambda s: abs(s + 3 * exclusions.SLOT_S - np.median(unix)))
    k = np.floor((unix - t0) / exclusions.SLOT_S).astype(int)
    outside = int(np.sum((k < 0) | (k >= exclusions.LST_HOUR_SLOTS)))
    k = np.clip(k, 0, exclusions.LST_HOUR_SLOTS - 1)
    return k, outside, {'lst_hour_start_utc': time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(t0)) + 'Z',
                        'slot_s': exclusions.SLOT_S, 'snapshots_outside_hour': outside}


def slant_factor_sq(elevation_deg):
    """M^2 = 1 / cos^2(chi'), sin(chi') = R_E cos(el) / (R_E + h): slant over vertical, squared, for a layer at LAYER_HEIGHT_M."""
    el = np.radians(np.asarray(elevation_deg, float))
    s = EARTH_RADIUS_M * np.cos(el) / (EARTH_RADIUS_M + LAYER_HEIGHT_M)
    return 1.0 / (1.0 - s ** 2)


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# ---- structure functions ---------------------------------------------------------------------------------------------------------
def pair_D(x, m):
    """x (A, T) values, m (A, T) bool.  Each antenna's mean over its valid snapshots is subtracted; returns D (A, A), the mean
    squared difference over the pair's common valid snapshots, and N (A, A), their number."""
    mf = m.astype(float)
    n = mf.sum(axis=1)
    xm = np.where(m, x, 0.0)
    mu = np.divide(xm.sum(axis=1), n, out=np.zeros_like(n), where=n > 0)
    xc = np.where(m, x - mu[:, None], 0.0)
    s2 = (xc ** 2) @ mf.T
    X = xc @ xc.T
    N = mf @ mf.T
    with np.errstate(invalid='ignore', divide='ignore'):
        D = (s2 + s2.T - 2 * X) / N
    return D, N


def pair_geometry(enu):
    d = enu[:, None, :2] - enu[None, :, :2]
    r = np.hypot(d[..., 0], d[..., 1])
    th = np.mod(np.arctan2(d[..., 0], d[..., 1]), np.pi)            # position angle east of north, 0-180 deg
    return r, th


def bin_edges():
    return np.logspace(np.log10(BIN_MIN_M), np.log10(BIN_MAX_M), N_LOG_BINS + 1)


def median_error(x):
    """The standard error of a sample median without a distributional assumption: half the distance between the sample
    quantiles at 0.5 -/+ 0.5 / sqrt(n), the order statistics n/2 -/+ sqrt(n)/2 that bound the median's binomial (sign-test)
    68% interval.  A bin's pair values are skewed and heavy-tailed (one antenna's bad solutions put values 1000 times the
    median into it), so 1.2533 std / sqrt(n), the normal-theory error of a median, overstated it up to 1000-fold (review
    2026-12-08)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float('nan')
    h = 0.5 / math.sqrt(n)
    lo, hi = np.quantile(x, [0.5 - h, 0.5 + h])
    return float(0.5 * (hi - lo))


def binned(D, N, r, use, th=None, angle_bins=False):
    """Bin the pairs (i < j, both antennas in use, N >= 2, BIN_MIN_M <= r < BIN_MAX_M) by length (and position angle).  Returns
    a list of bins: dict(r_lo, r_hi, r_med, n_pairs, D (median), D_err (median_error), [th_lo, th_hi, th_med])."""
    iu = np.triu_indices(D.shape[0], 1)
    sel = use[iu[0]] & use[iu[1]] & (N[iu] >= 2) & np.isfinite(D[iu]) & (r[iu] >= BIN_MIN_M) & (r[iu] < BIN_MAX_M)
    dv, rv = D[iu][sel], r[iu][sel]
    tv = th[iu][sel] if th is not None else None
    edges = bin_edges()
    out = []
    ib = np.clip(np.searchsorted(edges, rv, side='right') - 1, 0, N_LOG_BINS - 1)
    if angle_bins:
        ia = np.clip((tv / (np.pi / N_ANGLE_BINS)).astype(int), 0, N_ANGLE_BINS - 1)
    for k in range(N_LOG_BINS):
        for a in (range(N_ANGLE_BINS) if angle_bins else [None]):
            s = ib == k if a is None else (ib == k) & (ia == a)
            n = int(s.sum())
            if n < MIN_PAIRS_PER_BIN:
                continue
            x = dv[s]
            b = dict(r_lo=float(edges[k]), r_hi=float(edges[k + 1]), r_med=float(np.median(rv[s])), n_pairs=n,
                     D=float(np.median(x)), D_err=median_error(x))
            if a is not None:
                b.update(th_lo=float(a * 180.0 / N_ANGLE_BINS), th_hi=float((a + 1) * 180.0 / N_ANGLE_BINS),
                         th_med=float(np.degrees(np.median(tv[s]))))
            out.append(b)
    return out


def interp_at(bins, r0=D_AT_M):
    """D at r0 by log-log interpolation between the two bins around it (never extrapolated); (D, formal error) or (nan, nan)."""
    b = sorted([x for x in bins if x['D'] > 0 and np.isfinite(x['D'])], key=lambda x: x['r_med'])
    for lo, hi in zip(b[:-1], b[1:]):
        if lo['r_med'] <= r0 <= hi['r_med']:
            f = (math.log(r0) - math.log(lo['r_med'])) / (math.log(hi['r_med']) - math.log(lo['r_med']))
            val = math.exp((1 - f) * math.log(lo['D']) + f * math.log(hi['D']))
            rel = math.hypot((1 - f) * lo['D_err'] / lo['D'], f * hi['D_err'] / hi['D'])
            return val, val * rel
    return float('nan'), float('nan')


def fit_power_law(r, D, beta_fixed=None, th=None):
    """Least squares in log space of D = (r g(th) / r_diff)^beta + N; g = 1 (isotropic) unless th is given, then
    g = sqrt(cos^2(th - psi) / q + q sin^2(th - psi)) (psi: direction of least phase change).  Returns a dict with the values,
    the formal covariance of (ln r_diff, beta, ln N[, ln q, psi]) scaled by the residual variance, and the residuals."""
    from scipy.optimize import least_squares
    r, D = np.asarray(r, float), np.asarray(D, float)
    ok = np.isfinite(r) & np.isfinite(D) & (D > 0) & (r > 0)
    aniso = th is not None
    npar = (2 if beta_fixed is not None else 3) + (2 if aniso else 0)
    if ok.sum() < npar + 2:
        return {'ok': False, 'reason': f'{int(ok.sum())} usable bins, fewer than {npar + 2}'}
    lr, lD = np.log(r[ok]), np.log(D[ok])
    tt = np.asarray(th, float)[ok] if aniso else None

    def unpack(p):
        lrd = p[0]
        beta = beta_fixed if beta_fixed is not None else p[1]
        lN = p[1] if beta_fixed is not None else p[2]
        lq, psi = (p[-2], p[-1]) if aniso else (0.0, 0.0)
        return lrd, beta, lN, lq, psi

    def model(p):
        lrd, beta, lN, lq, psi = unpack(p)
        lg = 0.0
        if aniso:
            q = math.exp(lq)
            lg = 0.5 * np.log(np.cos(tt - psi) ** 2 / q + q * np.sin(tt - psi) ** 2)
        return np.logaddexp(beta * (lr + lg - lrd), lN)

    lo_b = [math.log(1.0)] + ([] if beta_fixed is not None else [0.05]) + [math.log(1e-12)] + ([0.0, -10.0] if aniso else [])
    hi_b = [math.log(1e9)] + ([] if beta_fixed is not None else [4.0]) + [math.log(1e3)] + ([math.log(50.0), 10.0] if aniso else [])
    N0 = max(float(np.min(D[ok])) * 0.5, 1e-12)
    best = None
    for b0 in ([beta_fixed] if beta_fixed is not None else [1.0, 1.6, 2.0]):
        for psi0 in (np.radians(np.arange(0, 180, 30)) if aniso else [None]):
            top = np.argmax(lr)
            excess = max(math.exp(lD[top]) - N0, math.exp(lD[top]) * 0.5)
            lrd0 = float(np.clip(lr[top] - math.log(excess) / b0, lo_b[0] + 1e-6, hi_b[0] - 1e-6))
            p0 = [lrd0] + ([] if beta_fixed is not None else [b0]) + [math.log(N0)] + ([math.log(2.0), psi0] if aniso else [])
            try:
                res = least_squares(lambda p: model(p) - lD, p0, bounds=(lo_b, hi_b), method='trf', x_scale='jac',
                                    max_nfev=2000)
            except Exception as e:                      # pragma: no cover
                continue
            if best is None or res.cost < best.cost:
                best = res
    if best is None:
        return {'ok': False, 'reason': 'the fit did not run'}
    n, p = len(lD), len(best.x)
    names = (['ln_r_diff'] + ([] if beta_fixed is not None else ['beta']) + ['ln_noise_floor']
             + (['ln_q', 'psi_rad'] if aniso else []))
    resid = best.fun
    s2 = float(np.sum(resid ** 2) / max(n - p, 1))
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * s2
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    if not (np.all(np.isfinite(cov)) and np.all(np.diag(cov) >= 0)):
        cov = np.full((p, p), np.nan)                   # a failed covariance gives NaN errors, never 0 (review 2026-12-08)
    sd = np.sqrt(np.diag(cov))
    lrd, beta, lN, lq, psi = unpack(best.x)
    shown = {'ln_r_diff': ('r_diff', math.exp, ' m'), 'beta': ('beta', float, ''),
             'ln_noise_floor': ('noise floor', math.exp, ' rad^2'), 'ln_q': ('q', math.exp, ''),
             'psi_rad': ('psi', float, ' rad')}
    at_bound, gated = [], []
    for i in range(p):
        for side, b in (('lower', lo_b[i]), ('upper', hi_b[i])):
            if abs(best.x[i] - b) < 1e-6:
                lab, f, unit = shown[names[i]]
                at_bound.append(f'{lab} {f(best.x[i]):.4g}{unit} at its {side} bound')
                # The floor at its lower bound is a floor of zero, inside the model's range (N >= 0): the bound exists only
                # because the fit works in ln N, and no fitted value depends on it.  Every other bound is a limit of the fit
                # that the headline values would follow, so the measurement gate refuses those (measurement_gate).
                if not (names[i] == 'ln_noise_floor' and side == 'lower'):
                    gated.append(at_bound[-1])
    free = beta_fixed is None
    out = {'ok': bool(best.success), 'reason': '' if best.success else best.message, 'r_diff_m': math.exp(lrd),
           'ln_r_diff_err': float(sd[0]), 'beta': float(beta), 'beta_err': float(sd[1]) if free else float('nan'),
           'noise_floor': math.exp(lN), 'cov_ln_r_beta': float(cov[0, 1]) if free else float('nan'),
           'parameter_names': names, 'cov': cov.tolist(),
           'rms_log_residual': float(math.sqrt(np.mean(resid ** 2))), 'n_bins': int(n),
           'r_fit_min_m': float(np.min(r[ok])), 'r_fit_max_m': float(np.max(r[ok])),
           'parameters_at_bound': at_bound, 'bounds_gated': gated, 'residual_log': [float(x) for x in resid], 'r_used': [float(x) for x in r[ok]]}
    if aniso:
        out['q'] = math.exp(lq)
        out['q_err'] = out['q'] * float(sd[-2])
        out['psi_deg'] = float(np.degrees(psi) % 180.0)
        out['psi_err_deg'] = float(np.degrees(sd[-1]))
    return out


def _propagate(fit, grad):
    """The formal error of a function of the fitted parameters from their FULL covariance (review 2026-12-08: ln r_diff and
    beta correlate at -0.97 to -0.99 on real hours, so errors propagated one parameter at a time overstate the error at 1 km
    six-fold).  grad: {parameter name: derivative}; parameters not named have derivative 0.  NaN when the covariance failed."""
    names = fit.get('parameter_names') or []
    C = np.asarray(fit.get('cov', []), float)
    if not names or C.shape != (len(names), len(names)) or not np.all(np.isfinite(C)):
        return float('nan')
    g = np.array([float(grad.get(n_, 0.0)) for n_ in names])
    v = float(g @ C @ g)
    return math.sqrt(v) if v >= 0 else float('nan')


def fit_D_at(fit, r0=D_AT_M):
    """The fitted curve (r0 / r_diff)^beta + N at r0 and its formal error (full covariance); isotropic fits only."""
    P = (r0 / fit['r_diff_m']) ** fit['beta']
    N = fit['noise_floor']
    err = _propagate(fit, {'ln_r_diff': -fit['beta'] * P, 'beta': math.log(r0 / fit['r_diff_m']) * P, 'ln_noise_floor': N})
    return P + N, err


def rdiff_at(fit, freq_hz, m2=1.0):
    """r_diff at freq_hz (m) and its relative formal error (full covariance) from a 60 MHz fit, optionally vertical (divide D
    by m2): r_diff scales as nu^(2/beta) and as m2^(1/beta)."""
    if not fit.get('ok') and 'r_diff_m' not in fit:
        return float('nan'), float('nan')
    beta, lr = fit['beta'], math.log(fit['r_diff_m'])
    c = (2.0 * math.log(freq_hz / REFERENCE_FREQ_HZ) + math.log(m2))
    val = math.exp(lr + c / beta)
    return val, _propagate(fit, {'ln_r_diff': 1.0, 'beta': -c / beta ** 2})


# ---- the joint fit across subbands -----------------------------------------------------------------------------------------------
def _snapshot_objective(ph, w, c1, dT):
    """sum_b w cos(ph_b - c1_b dT) for each antenna (ph, w: (B, A); dT: (A,))."""
    return np.sum(w * np.cos(ph - c1[:, None] * dT[None, :]), axis=0)


def tec_fit(dphi, w, x1, xn, x3, block, third, low=None):
    """The joint fit (module docstring).  dphi (B, A, T) hour-mean-subtracted phases (rad), w (B, A, T) weights (0 = invalid),
    x1, xn, x3 (B,) the subbands' <1/nu>, <nu>, <1/nu^3>, block (T,) 10-minute block of each snapshot, third: fit the nu^-3
    term (the --third-order option), low (B,) bool: the subbands with a channel below THIRD_ORDER_BELOW_HZ.  The nu^-3 term
    is fitted PER ANTENNA AND SNAPSHOT, where that antenna has at least THIRD_ORDER_MIN_SUBBANDS valid subbands, one of them
    low (review 2026-12-08: an antenna valid only at 64-82 MHz had dT and e3 nearly degenerate and fitted 14.8 rad rms);
    elsewhere dT is fitted with the per-block delay and constant alone.  An antenna-snapshot needs 3 valid subbands.
    Returns dict(dT (A, T) milli-TECU, NaN where not determined; e3 (A, T) rad at 60 MHz, NaN where the term is not fitted;
    dtau_ns, dc (A, n_blocks); residual (B, A, T) rad; valid (A, T); third (A, T) where the nu^-3 term was fitted)."""
    B, A, T = dphi.shape
    c1 = -K_RAD_HZ_PER_TECU * TEC_SCALE * np.asarray(x1, float)          # rad per milli-TECU
    cn = 2 * np.pi * np.asarray(xn, float) * DELAY_SCALE_NS              # rad per ns
    c3 = REFERENCE_FREQ_HZ ** 3 * np.asarray(x3, float) if third else np.zeros(B)
    low = np.ones(B, bool) if low is None else np.asarray(low, bool)
    w = np.where(np.isfinite(dphi) & (w > 0), w, 0.0)
    ph = np.where(w > 0, dphi, 0.0)
    nval = (w > 0).sum(axis=0)
    use3 = (bool(third) & (nval >= THIRD_ORDER_MIN_SUBBANDS) & (w[low] > 0).any(axis=0)) if low.any() else np.zeros((A, T), bool)
    valid = nval >= 3
    w = w * valid[None]
    # -- start values: per snapshot the better of the grid's best dT and the previous snapshot's dT, then 1-D Newton
    grid = np.arange(-TEC_GRID_HALF_RANGE_MTECU, TEC_GRID_HALF_RANGE_MTECU + TEC_GRID_STEP_MTECU / 2, TEC_GRID_STEP_MTECU)
    dT = np.zeros((A, T))
    prev = np.zeros(A)
    cg = c1[:, None] * grid[None, :]                                    # (B, G)
    for t in range(T):
        wt, pt = w[:, :, t], ph[:, :, t]
        if not wt.any():
            continue
        L = np.einsum('ba,bag->ag', wt, np.cos(pt[:, :, None] - cg[:, None, :]))
        gbest = grid[np.argmax(L, axis=1)]
        use_prev = _snapshot_objective(pt, wt, c1, prev) > _snapshot_objective(pt, wt, c1, gbest)
        x = np.where(use_prev, prev, gbest)
        for _ in range(6):
            r = pt - c1[:, None] * x[None, :]
            g1 = np.sum(wt * np.sin(r) * c1[:, None], axis=0)
            h1 = np.sum(wt * np.maximum(np.cos(r), CURVATURE_FLOOR) * c1[:, None] ** 2, axis=0)
            x = x + np.divide(g1, h1, out=np.zeros(A), where=h1 > 0)
        dT[:, t] = np.where(valid[:, t], x, 0.0)
        prev = np.where(valid[:, t], x, prev)
    # -- joint Gauss-Newton per antenna and block (Schur complement over the per-snapshot parameters)
    nb = int(block.max()) + 1 if T else 0
    e3 = np.zeros((A, T))
    dtau = np.zeros((A, nb))
    dc = np.zeros((A, nb))
    onehot = np.zeros((T, nb))
    onehot[np.arange(T), block] = 1.0

    def objective(dT_, e3_, dtau_, dc_):
        m = (c1[:, None, None] * dT_[None] + c3[:, None, None] * e3_[None] + cn[:, None, None] * dtau_[:, block][None]
             + dc_[:, block][None])
        f = np.sum(w * np.cos(ph - m), axis=0)                          # (A, T)
        return f @ onehot                                               # per (antenna, block)

    J1, J3 = c1[:, None, None], c3[:, None, None] * use3[None]         # the nu^-3 term only where use3
    Jn = cn[:, None, None]
    for _ in range(NEWTON_ITERATIONS):
        m = c1[:, None, None] * dT[None] + c3[:, None, None] * e3[None] + Jn * dtau[:, block][None] + dc[:, block][None]
        r = ph - m
        ws = w * np.sin(r)
        wc = w * np.maximum(np.cos(r), CURVATURE_FLOOR)
        # per snapshot: H_tt (p x p), g_t (p), coupling H_tf (p x 2)
        h11 = np.sum(wc * J1 ** 2, axis=0)
        g1 = np.sum(ws * J1, axis=0)
        h1n = np.sum(wc * J1 * Jn, axis=0)
        h1c = np.sum(wc * J1, axis=0)
        if third:
            h33 = np.sum(wc * J3 ** 2, axis=0)
            h13 = np.sum(wc * J1 * J3, axis=0)
            g3 = np.sum(ws * J3, axis=0)
            h3n = np.sum(wc * J3 * Jn, axis=0)
            h3c = np.sum(wc * J3, axis=0)
            det = h11 * h33 - h13 ** 2
            two = use3 & (det > 0)
            det = np.where(two, det, np.inf)
            inv1 = np.divide(1.0, h11, out=np.zeros_like(h11), where=h11 > 0)
            # where the term is not fitted (J3 = 0 there) the 2 x 2 inverse reduces to the dT-only one
            i11, i33, i13 = np.where(two, h33 / det, inv1), np.where(two, h11 / det, 0.0), np.where(two, -h13 / det, 0.0)
            # H_ft H_tt^-1 H_tf and H_ft H_tt^-1 g_t, summed over the block's snapshots
            a_n = i11 * h1n + i13 * h3n
            a_c = i11 * h1c + i13 * h3c
            b_n = i13 * h1n + i33 * h3n
            b_c = i13 * h1c + i33 * h3c
            s_nn = h1n * a_n + h3n * b_n
            s_nc = h1n * a_c + h3n * b_c
            s_cc = h1c * a_c + h3c * b_c
            u1 = i11 * g1 + i13 * g3
            u3 = i13 * g1 + i33 * g3
            t_n = h1n * u1 + h3n * u3
            t_c = h1c * u1 + h3c * u3
        else:
            inv = np.divide(1.0, h11, out=np.zeros_like(h11), where=h11 > 0)
            s_nn, s_nc, s_cc = h1n ** 2 * inv, h1n * h1c * inv, h1c ** 2 * inv
            t_n, t_c = h1n * g1 * inv, h1c * g1 * inv
        Hnn = np.sum(wc * Jn ** 2, axis=0) @ onehot - s_nn @ onehot
        Hnc = np.sum(wc * Jn, axis=0) @ onehot - s_nc @ onehot
        Hcc = np.sum(wc, axis=0) @ onehot - s_cc @ onehot
        gn = np.sum(ws * Jn, axis=0) @ onehot - t_n @ onehot
        gc = np.sum(ws, axis=0) @ onehot - t_c @ onehot
        dd = Hnn * Hcc - Hnc ** 2
        okb = dd > 1e-12 * np.maximum(Hnn * Hcc, 1e-300)
        dd = np.where(okb, dd, np.inf)
        d_tau = (Hcc * gn - Hnc * gc) / dd
        d_c = (Hnn * gc - Hnc * gn) / dd
        dtn, dcn = d_tau[:, block], d_c[:, block]
        rhs1 = g1 - h1n * dtn - h1c * dcn
        if third:
            rhs3 = g3 - h3n * dtn - h3c * dcn
            d_T = i11 * rhs1 + i13 * rhs3
            d_3 = i13 * rhs1 + i33 * rhs3
        else:
            d_T = np.divide(rhs1, h11, out=np.zeros_like(h11), where=h11 > 0)
            d_3 = np.zeros_like(d_T)
        f0 = objective(dT, e3, dtau, dc)
        step = np.ones((A, nb))
        accepted = np.zeros((A, nb), bool)
        for _h in range(5):
            sb = step[:, block]
            cand = (dT + sb * d_T, e3 + sb * d_3, dtau + step * d_tau, dc + step * d_c)
            f1 = objective(*cand)
            better = (f1 >= f0 - 1e-12) & ~accepted
            bb = better[:, block]
            dT, e3 = np.where(bb, cand[0], dT), np.where(bb, cand[1], e3)
            dtau, dc = np.where(better, cand[2], dtau), np.where(better, cand[3], dc)
            accepted |= better
            step = np.where(accepted, step, step * 0.5)
            if accepted.all():
                break
        if np.nanmax(np.abs(np.where(accepted[:, block], d_T, 0.0))) < 1e-7:
            break
    m = c1[:, None, None] * dT[None] + J3 * e3[None] + Jn * dtau[:, block][None] + dc[:, block][None]
    resid = np.where(w > 0, _wrap(ph - m), np.nan)
    return dict(dT=np.where(valid, dT, np.nan), e3=np.where(valid & use3, e3, np.nan), dtau_ns=dtau, dc=dc, residual=resid,
                valid=valid, third=valid & use3)


# ---- one source in one hour ------------------------------------------------------------------------------------------------------
def _curve(bins, fit=None, scale=1.0):
    rows = []
    for i, b in enumerate(bins):
        row = dict(b)
        row['D'] *= scale
        row['D_err'] *= scale
        if fit is not None and fit.get('ok') is not None and 'r_diff_m' in fit:
            fitted = ((b['r_med'] / fit['r_diff_m']) ** fit['beta'] + fit['noise_floor'])
            row['D_fit'] = fitted * scale
            row['residual_log'] = math.log(b['D'] / fitted) if b['D'] > 0 else float('nan')
        rows.append(row)
    return rows


def _jackknife(values):
    """Delete-one jackknife standard error; undefined (NaN) with fewer than two values or when a leave-one-out value is not
    finite (a failed leave-one-out fit makes the jackknife undefined, review 2026-12-08)."""
    v = np.asarray(list(values), float)
    n = len(v)
    if n < 2 or not np.all(np.isfinite(v)):
        return float('nan')
    return float(math.sqrt((n - 1) / n * np.sum((v - v.mean()) ** 2)))


def _ln_jackknife(values):
    v = np.asarray(list(values), float)
    if not np.all(np.isfinite(v) & (v > 0)):
        return float('nan')
    return _jackknife(np.log(v))


def _source_curve_D60(dT, valid, use_ant, r, th=None, angle_bins=False):
    D, N = pair_D(dT, valid & use_ant[:, None])
    conv = (K_RAD_HZ_PER_TECU * TEC_SCALE / REFERENCE_FREQ_HZ) ** 2      # milli-TECU^2 -> rad^2 at 60 MHz
    return binned(D * conv, N, r, use_ant, th=th, angle_bins=angle_bins)


def _dispersive(per, idx):
    """The dispersive admission (design 4.5) over the per-subband entries per[i], i in idx: the reasons against, and the
    fitted alpha.  In every subband on its own, D(1 km) minus that subband's fitted floor ('excess_rad2') must be positive,
    and these values must fall as nu^alpha with |alpha - ALPHA_EXPECTED| <= ALPHA_TOLERANCE.  The hour applies it to the
    hour's subbands (analyze_source), the 6-hour window to the window's (_window_source)."""
    why = []
    ex = [(per[i]['freq_mean_hz'], per[i].get('excess_rad2', float('nan'))) for i in idx]
    bad = [per[i]['band'] for i in idx if not (np.isfinite(per[i].get('excess_rad2', float('nan'))) and per[i]['excess_rad2'] > 0)]
    alpha = float('nan')
    if bad:
        why.append('D(1 km) minus the floor is not positive (or not measured) in ' + ', '.join(bad))
    elif len(ex) >= 2:
        lx = np.log([x[0] for x in ex])
        ly = np.log([x[1] for x in ex])
        alpha = float(np.polyfit(lx, ly, 1)[0])
        if abs(alpha - ALPHA_EXPECTED) > ALPHA_TOLERANCE:
            why.append(f'not dispersive: excess falls as nu^{alpha:.2f}, outside {ALPHA_EXPECTED:+.1f} '
                       f'+/- {ALPHA_TOLERANCE}')
    else:
        why.append('fewer than two subbands for the frequency dependence')
    return why, alpha


def _second_fit(sub, per, dphi, wgt, iblock, r, block, m2, el, used_t, primary=None):
    """The second joint fit of one source (its entry above_40MHz): the subbands at or above SECOND_FIT_ABOVE_HZ only, without
    the nu^-3 term (review 2026-12-08: on two real hours the two fits differed 1.5-6 fold in r_diff).  It is the hour's
    headline since 2026-12-22 (_headline).  Its admission is its own (the same two conditions on ITS subbands): a subband below 40 MHz
    that the source fails in does not refuse the fit that leaves that subband out.  It is tried whatever the fit over all
    subbands gave (review 2026-12-09: a failed structure-function fit of the all-subband series ended the source before this
    fit was tried), and 'reasons' holds ITS reasons for a missing value, never the other fit's.  The arguments are
    analyze_source's own: sub and per (the subbands and their structure functions), dphi and wgt (B, A, T), iblock (the
    blocks of the delay and constant), r, block, and the hour's m2 (mean squared slant factor), el (elevations) and used_t
    (solved snapshots).  primary: (the subbands of the all-subband joint fit, its dT, where dT is finite, its antennas in
    use) when that fit had no nu^-3 term; where its subbands are this fit's, the two are one fit and it is not run twice."""
    hi_all = [i for i, x in enumerate(sub) if x['freq_min_hz'] >= SECOND_FIT_ABOVE_HZ]
    hi = [i for i in hi_all if sub[i]['present']]
    low40 = [sub[i]['band'] for i in hi_all if sub[i]['solved_fraction'] < MIN_SOLVED_FRACTION]
    why40, alpha40 = _dispersive(per, hi_all)
    a40 = {'subbands': [sub[i]['band'] for i in hi], 'alpha': alpha40,
           'reasons': ([f'solved in fewer than {MIN_SOLVED_FRACTION:.0%} of the snapshots in {", ".join(low40)}'] if low40 else [])
           + why40}
    if len(hi) < 3:
        a40['reasons'].append(f'{len(hi)} subbands at or above {SECOND_FIT_ABOVE_HZ / 1e6:.0f} MHz: too few for the joint fit')
    else:
        same = primary[1:] if primary is not None and hi == primary[0] else None        # the same fit
        _joint_above(a40, hi, 'joint fit, subbands above 40 MHz', sub, dphi, wgt, iblock, r, block, m2, el, used_t, same)
    a40['admitted'] = not a40['reasons']
    return a40


def _joint_above(entry, idx, label, sub, dphi, wgt, iblock, r, block, m2, el, used_t, fitted=None):
    """The joint fit on the subbands idx alone, without the nu^-3 term: its values, and the gate's reasons, are added to
    ``entry`` (_second_fit's or _censored_fit's, whose arguments these are).  fitted: (dT, where it is finite, the antennas
    in use) when that very fit exists already."""
    if fitted is not None:
        dT, vT, use = fitted
    else:
        dT = tec_fit(dphi[idx], wgt[idx], [sub[i]['x1'] for i in idx], [sub[i]['xn'] for i in idx],
                     [sub[i]['x3'] for i in idx], iblock, False)['dT']
        vT = np.isfinite(dT)
        use = _antennas_in_use(vT)
        entry['antennas_used'] = int(use.sum())
    jv = _joint_values(dT, vT, use, r, block, m2, label, _delete_block(dT, vT, r, block, el, used_t))
    entry['reasons'].extend(jv.pop('reasons'))
    for k in ('fit', 'bins', 'blocks'):
        jv.pop(k, None)
    entry.update(jv)


# What the noise-floor test says of a source in the subbands at or above SECOND_FIT_ABOVE_HZ (_censored_fit's 'case')
NOT_NEEDED = 'not needed: the fit above 40 MHz is admitted'
CENSORED = 'highest subbands below the noise floor'
DATA_PROBLEM = 'data problem'
NOT_SOLVED = 'solved in too few snapshots'
OTHER_REASON = 'not a matter of the noise floor'
BELOW_FLOOR = 'D(1 km) is not above the noise floor'          # why a subband is left out of a refit
OUTER_MISSING = 'outer antennas missing'                      # the first words of the reason where no baselines reach 1 km


def refit_minimum(left_out_reasons):
    """The fewest subbands from which the refit of a source is reported, whichever refit it is; left_out_reasons: {subband left out:
    what is wrong with it}."""
    return REFIT_MIN_SUBBANDS_NO_OUTER if len(bad_subbands(left_out_reasons)) < len(left_out_reasons) else REFIT_MIN_SUBBANDS


def bad_subbands(left_out_reasons):
    """The subbands left out for another reason than missing outer antennas: these count against MAX_BAD_SUBBANDS."""
    return [b for b, why in left_out_reasons.items() if not why.startswith(OUTER_MISSING)]


def _censored_fit(sub, per, a40, dphi, wgt, iblock, r, block, m2, el, used_t):
    """The refit of one source without its highest subbands (its entry censored_above_40MHz; design PEEL_QA_IN_V2 3.3, Gregg
    2026-12-22: "refit censored hours with the subbands above the noise floor instead of dropping them").  A quiet hour's
    screen falls as nu^-2 and drops below the noise floor in the highest subbands first; that is a weak ionosphere, not bad
    data.  'case' says what the noise-floor test of the dispersive admission (_dispersive: D(1 km) minus the subband's
    fitted floor is positive) found in the subbands at or above SECOND_FIT_ABOVE_HZ:
      NOT_NEEDED    a40 (_second_fit's entry) is admitted: there is nothing to refit;
      CENSORED      the test fails in the highest subbands only: every failing subband lies above every passing one, at least
                    3 pass (the joint fit has three values per antenna), D(1 km) and the floor are measured in every subband
                    and the source is solved in enough snapshots of each.  The joint fit is repeated on the passing subbands.
                    Its admission is REFIT_MIN_SUBBANDS subbands (a refit from fewer keeps its values and the reason, and
                    is not reported), the measurement gate and the shallow side of the alpha test: an excess that falls more
                    slowly than nu^(ALPHA_EXPECTED + ALPHA_TOLERANCE) over those subbands is not dispersive, and no floor
                    explains it.  The steep side does not refuse it.  The excess of the highest passing subband is by selection close to
                    zero, and the fitted floor (that of the short baselines, between the noisier core antennas) is higher
                    than the noise at 1 km; both make the excess of a purely dispersive screen fall faster than nu^-2.5 in
                    nearly every synthetic hour (CENSORED_CALIBRATION).  'alpha' is recorded whatever it is;
      DATA_PROBLEM  the test fails in scattered subbands, in the middle, at the low end or nearly everywhere, or D(1 km) or
                    the floor could not be measured in a subband (no antenna pairs near 1 km, for one), or the source is
                    solved in too few snapshots (MIN_SOLVED_FRACTION) of some subbands and in enough of others.  No refit here
                    (_good_subbands_fit makes it from the good subbands); the
                    subbands are named, each with its own reason: one that is not solved is not judged against the floor;
      NOT_SOLVED    the source is solved in too few snapshots of EVERY subband (it rises or sets, for one): there is nothing
                    to judge against the floor, and no subband is at fault;
      OTHER_REASON  no subband fails the test: the source is refused for another reason (its own, in a40), and no subband is
                    left out for it.  When the alpha test alone fails, that is this case: an excess that is positive
                    everywhere and does not fall as nu^-2 is not explained by a floor in the highest subbands.
    The gate's reasons against the fit above 40 MHz (a parameter at its bound, for one) do not count against a CENSORED
    source: they come from the fit that holds the subbands without signal.  'reasons' holds this entry's own reasons.
    ONE BAD SUBBAND, 82 MHz for example, therefore gives: below the floor, a refit without it; solved in none or in too few of
    the hour's snapshots, or absent from the subband's file, a data problem that names it, and _good_subbands_fit's refit.  A
    subband whose FILE is absent from the hour (or was refused) is no failure of a source: the ordinary fit is made of the
    subbands that are there, as in the 2026 nights, which have no 73 MHz.  The status text gives their number and the record's subbands_missing names the rest."""
    hi = [i for i, x in enumerate(sub) if x['freq_min_hz'] >= SECOND_FIT_ABOVE_HZ]
    unsolved = [i for i in hi if sub[i]['solved_fraction'] < MIN_SOLVED_FRACTION]
    ex = {i: per[i].get('excess_rad2') for i in hi if i not in unsolved}
    good = [i for i, x in ex.items() if _finite(x) and x > 0]
    bad = [i for i, x in ex.items() if _finite(x) and x <= 0]
    unknown = [i for i, x in ex.items() if not _finite(x)]

    def names(ix):
        return [sub[i]['band'] for i in ix]
    out = {'case': OTHER_REASON, 'subbands': [], 'subbands_left_out': [], 'subbands_above_floor': names(good),
           'subbands_below_floor': names(bad), 'subbands_not_measured': names(unknown), 'subbands_not_solved': names(unsolved),
           'reasons': [], 'admitted': False}
    if a40['admitted']:
        out['case'] = NOT_NEEDED
        return out
    if not (unsolved or bad or unknown):
        out['reasons'] = list(a40['reasons'])
        return out
    if unsolved:
        out['reasons'].append(f'solved in fewer than {MIN_SOLVED_FRACTION:.0%} of the snapshots in {", ".join(names(unsolved))}')
        if len(unsolved) == len(hi):
            out['case'] = NOT_SOLVED
            return out
    if unknown:
        out['reasons'].append('D(1 km) or its floor is not measured in ' + ', '.join(names(unknown)))
    if bad and good and min(bad) < max(good):
        out['reasons'].append(f'D(1 km) minus the floor is not positive in {", ".join(names(bad))}, and these are not the '
                              'highest subbands only')
    elif bad and len(good) < 3:
        out['reasons'].append(f'D(1 km) minus the floor is not positive in {", ".join(names(bad))}, which leaves {len(good)} '
                              'of the 3 subbands the joint fit needs')
    elif bad and out['reasons']:                  # the highest subbands, beside one that is not measured or not solved
        out['reasons'].append(f'D(1 km) minus the floor is not positive in {", ".join(names(bad))}')
    if out['reasons']:
        out['case'] = DATA_PROBLEM
        return out
    out.update(case=CENSORED, subbands=names(good), subbands_left_out=names(bad))
    least = refit_minimum(dict.fromkeys(names(bad), BELOW_FLOOR))
    if len(good) < least:
        out['reasons'].append(f'D(1 km) minus the floor is not positive in {", ".join(names(bad))}: the refit has {len(good)} '
                              f'subbands and is reported from {least} on')
    out['alpha'] = _dispersive(per, good)[1]
    if out['alpha'] > ALPHA_EXPECTED + ALPHA_TOLERANCE:
        out['reasons'].append(f'not dispersive: excess falls as nu^{out["alpha"]:.2f}, more slowly than '
                              f'nu^{ALPHA_EXPECTED + ALPHA_TOLERANCE:.1f}')
    _joint_above(out, good, 'joint fit, highest subbands left out', sub, dphi, wgt, iblock, r, block, m2, el, used_t)
    out['admitted'] = not out['reasons']
    return out


def _outer_antennas_missing(sources):
    """{subband: the longest baselines there (m, the median of the longest bin)} of the hour's subbands in which no source has baselines
    of 1 km: the outer antennas gave no solution there, for whatever source."""
    longest = {}
    for s in sources:
        for e in s.get('subbands', []):
            if e.get('longest_bin_m') is not None:
                longest[e['band']] = max(longest.get(e['band'], 0.0), e['longest_bin_m'])
    return {b: m for b, m in longest.items() if m < D_AT_M}


def _good_subbands_fit(sub, per, cens, dphi, wgt, iblock, r, block, m2, el, used_t):
    """The fit of one source from its good subbands at or above SECOND_FIT_ABOVE_HZ (its entry good_above_40MHz; Gregg 2026-12-25: an
    hour with one or two bad subbands, or without the outer antennas in some of them, gets a measured value from its good subbands,
    the bad ones named).  It is made where the noise-floor test found a data problem (cens, _censored_fit's entry, case
    DATA_PROBLEM), and there only: a source that is admitted, or refitted without its highest subbands, keeps its value.  BAD is what
    the tests of the other fits say, no more: D(1 km) minus the floor is not positive, D(1 km) or the floor is not measured (without
    the outer antennas there are no baselines of 1 km), or the source is solved in fewer than MIN_SOLVED_FRACTION of the
    snapshots.  Every other subband is good, and the joint fit is repeated on these.  It is admitted by the measurement gate and the
    alpha test of every other fit (_dispersive, both sides), with at most MAX_BAD_SUBBANDS bad subbands, not counting those without
    the outer antennas, and from refit_minimum good ones on.  A fit that is not admitted keeps its values and the reasons.
    'left_out_reasons' says of every subband that is left out what is wrong with it."""
    out = {'tried': cens['case'] == DATA_PROBLEM, 'subbands': [], 'subbands_left_out': [], 'left_out_reasons': {}, 'reasons': [],
           'admitted': False}
    if not out['tried']:
        return out
    by = {x['band']: i for i, x in enumerate(sub)}
    good = [by[b] for b in cens['subbands_above_floor']]
    why = out['left_out_reasons']
    for b in cens['subbands_below_floor']:
        why[b] = BELOW_FLOOR
    for b in cens['subbands_not_measured']:
        m = per[by[b]].get('longest_bin_m')
        why[b] = (f'{OUTER_MISSING}: no baselines of 1 km, the longest are {m:.0f} m' if m is not None and m < D_AT_M else
                  'D(1 km) or its floor is not measured')
    for b in cens['subbands_not_solved']:
        why[b] = f'solved in {sub[by[b]]["solved_fraction"]:.0%} of the snapshots'
    out['subbands_left_out'] = [x['band'] for x in sub if x['band'] in why]
    out['left_out_reasons'] = {b: why[b] for b in out['subbands_left_out']}
    out['subbands'] = [sub[i]['band'] for i in good]
    bad, least, above = bad_subbands(out['left_out_reasons']), refit_minimum(why), f'above {SECOND_FIT_ABOVE_HZ / 1e6:.0f} MHz'
    if len(bad) > MAX_BAD_SUBBANDS:
        out['reasons'].append(f'{len(bad)} bad subbands {above} ({", ".join(bad)}): a value is reported with at most {MAX_BAD_SUBBANDS}')
    if len(good) < least:
        out['reasons'].append(f'{len(good)} good subbands {above}: a value is reported from {least} on')
    if len(good) < 3:                             # the joint fit has three values per antenna
        return out
    law, out['alpha'] = _dispersive(per, good)
    out['reasons'].extend(law)
    _joint_above(out, good, 'joint fit, bad subbands left out', sub, dphi, wgt, iblock, r, block, m2, el, used_t)
    out['admitted'] = not out['reasons']
    return out


def _bound_at_1km(x, m, r):
    """D(1 km) of one subband's phases x (A, T; valid where m) with the noise in it, and the baseline (m) it is read at.  Where
    the antennas in use do not reach 1 km (the outer ones off the air), the longest bin's D times (1 km / its length)^2: no
    structure function grows faster, so that is an upper bound too.  (nan, nan) without a bin."""
    D, N = pair_D(np.nan_to_num(x), m)
    bins = binned(D, N, r, m.any(axis=1))
    d = interp_at(bins)[0]
    if np.isfinite(d):
        return d, D_AT_M
    b = max((b for b in bins if b['D'] > 0), key=lambda b: b['r_med'], default=None)
    if b is None or b['r_med'] >= D_AT_M:
        return float('nan'), float('nan')
    return b['D'] * (D_AT_M / b['r_med']) ** LIMIT_SLOPE, b['r_med']


def _lower_limit(sub, per, dphi, r, block, m2, el, used_t, grid):
    """The lower limit on the diffractive scale from one source (its entry limit_above_40MHz), whatever its fits gave.  In each
    subband at or above SECOND_FIT_ABOVE_HZ that is solved in at least MIN_SOLVED_FRACTION of the HOUR's snapshots (grid; a subband
    with fewer images than the others is not solved in the rest) and in LIMIT_MIN_MINUTES of them, D(1 km) is read
    from the measured structure function without taking a floor off (_bound_at_1km), scaled to 60 MHz and the vertical, and
    raised by LIMIT_SIGMAS standard errors (the widened jackknife over the 10-minute blocks).  Every one of these is an upper
    bound on the ionosphere's D(1 km); the entry's is the smallest, and names its subband.  With the steepest slope there is
    (LIMIT_SLOPE) it gives the smallest r_diff that the hour allows; a bound above LIMIT_MAX_BOUND_RAD2 gives none.  The limit is on the
    same quantity as the measured value: the phase that changes within the hour (each antenna's hour mean is taken off in both),
    in the direction of this source.  noise_60MHz_vertical_rad2 is the source's own noise in the same units (the XX - YY phase,
    median over ALL its solved subbands above 40 MHz, with a limit or not: the hour's source is chosen by it before anything is known
    of the limits, _hour_limit); None without a value, and noise_missing_subbands names the subbands without one."""
    out = {'subband': None, 'subbands': [], 'refused': {}, 'by_subband': {}, 'reasons': [], 'noise_60MHz_vertical_rad2': None,
           'noise_missing_subbands': [], 'elevation_mean_deg': float(np.nanmean(el[used_t]))}
    noise = []
    dt_min = float(np.median(np.diff(grid))) / 60.0 if len(grid) > 1 else 0.0
    for i, s in enumerate(sub):
        if s['freq_min_hz'] < SECOND_FIT_ABOVE_HZ:
            continue
        n, scale = int(np.sum(s['solved'])), (s['nu'] / REFERENCE_FREQ_HZ) ** 2 / m2
        if n:
            noise.append(per[i].get('xy_implied_floor_rad2', float('nan')) * scale)
            if not np.isfinite(noise[-1]):
                out['noise_missing_subbands'].append(s['band'])
        if n < MIN_SOLVED_FRACTION * len(grid):
            out['refused'][s['band']] = f'solved in {n / len(grid):.0%} of the hour\'s snapshots'
            continue
        if n * dt_min < LIMIT_MIN_MINUTES:
            out['refused'][s['band']] = f'{n * dt_min:.0f} minutes of snapshots, fewer than {LIMIT_MIN_MINUTES:g}'
            continue
        m = np.isfinite(dphi[i])
        d, at = _bound_at_1km(dphi[i], m & _antennas_in_use(m)[:, None], r)
        if not np.isfinite(d):
            out['refused'][s['band']] = 'no structure function'
            continue
        if d * (at / D_AT_M) ** LIMIT_SLOPE > LIMIT_MAX_D_RAD2:                   # as measured, at the baseline it is read at
            out['refused'][s['band']] = (f'D({at:.0f} m) is {d * (at / D_AT_M) ** LIMIT_SLOPE:.2g} rad^2, above '
                                         f'{LIMIT_MAX_D_RAD2:g}: the phases wrap, or are noise')
            continue
        one = []
        for k in sorted(set(block[used_t])):
            mk = m & (block != k)[None]
            keep = (block != k) & used_t
            m2k = float(np.nanmean(slant_factor_sq(el[keep]))) if keep.any() else float('nan')
            one.append(_bound_at_1km(dphi[i], mk & _antennas_in_use(mk)[:, None], r)[0] / m2k)
        err = JACKKNIFE_WIDENING_D1KM * _ln_jackknife(one)
        if not np.isfinite(err):
            out['refused'][s['band']] = 'jackknife error undefined'
            continue
        out['by_subband'][s['band']] = {'D1km_60MHz_vertical_with_noise_rad2': d * scale, 'read_at_m': at, 'ln_err_widened_jackknife': err,
                                        'D1km_60MHz_vertical_upper_rad2': d * scale * math.exp(LIMIT_SIGMAS * err),
                                        'minutes_used': n * dt_min}
    out['subbands'] = list(out['by_subband'])
    noise = [x for x in noise if np.isfinite(x)]
    if noise:
        out['noise_60MHz_vertical_rad2'] = float(np.median(noise))
    if not out['subbands']:
        why = {}
        for b, x in out['refused'].items():
            why.setdefault(x, []).append(b)
        out['reasons'] = [f'{", ".join(b)}: {x}' for x, b in why.items()] or [
            f'no subband at or above {SECOND_FIT_ABOVE_HZ / 1e6:.0f} MHz']
        return out
    best = min(out['subbands'], key=lambda b: out['by_subband'][b]['D1km_60MHz_vertical_upper_rad2'])
    bound = out['by_subband'][best]['D1km_60MHz_vertical_upper_rad2']
    if bound > LIMIT_MAX_BOUND_RAD2:
        out['reasons'].append(f'the smallest bound on D(1 km), {bound:.2g} rad^2 at {best}, is above {LIMIT_MAX_BOUND_RAD2:g} rad^2: '
                              'the scale may be below 1 km, where there is no limit')
        return out
    out.update(out['by_subband'][best], subband=best, **_limit_scales(bound))
    return out


def _limit_scales(d1):
    """r_diff at the frequencies of SCALES (m) that an upper bound d1 (rad^2 at 60 MHz) on D(1 km) allows at least; None where d1 at that
    frequency is above 1 rad^2: the scale may then be below 1 km, and the smallest one would follow from the shallowest slope."""
    out = {}
    for q, f in SCALES.items():
        d = d1 * (REFERENCE_FREQ_HZ / f) ** 2
        out[f'{q}_lower_m'] = D_AT_M * d ** (-1.0 / LIMIT_SLOPE) if d <= 1.0 else None
    return out


def _limit_source(sources):
    """The source that speaks for the hour's lower limit: (the entry of the one with the least noise of its own (XX - YY) at or
    above LIMIT_MIN_ELEVATION_DEG, or None; the sources up there that are solved above 40 MHz but have no value of their noise,
    and so cannot be compared).  Its limit plays no part in the choice (_hour_limit)."""
    high = [(s, s['limit_above_40MHz']) for s in sources
            if ((s.get('limit_above_40MHz') or {}).get('elevation_mean_deg') or 0.0) >= LIMIT_MIN_ELEVATION_DEG]
    known = [(s, x['noise_60MHz_vertical_rad2']) for s, x in high if x['noise_60MHz_vertical_rad2'] is not None]
    return (min(known, key=lambda k: k[1])[0] if known else None,
            [s['source'] for s, x in high if x['noise_60MHz_vertical_rad2'] is None and x['noise_missing_subbands']])


def _hour_limit(sources):
    """(the hour's lower limit or None, why there is none or None).  FIRST the source, the least noisy one (_limit_source), THEN its
    limit; where it gives none the hour has none, and the reason names the source and what stood in the way.  The next
    source would give a limit only because the least noisy one, in which a strong ionosphere shows best, was passed over
    (LST 00h 2026-11-03: Cas A has D(1 km) of 2 rad^2, Cyg A a bound of 0.09 rad^2).  Nor is it chosen by the limit: the largest of
    several would favor the direction, and the jackknife, that happen to come out quiet, and would hold less often than
    stated.  It is a limit toward that source: two directions of one hour differ by a factor 2.4 in D(1 km) (median of 14 nights)."""
    s, unknown = _limit_source(sources)
    left = f'not compared, as they have no XX - YY noise value: {", ".join(unknown)}' if unknown else ''
    if s is None:
        return None, left or f'no source solved above 40 MHz at a mean elevation of {LIMIT_MIN_ELEVATION_DEG:.0f} deg or higher'
    x = s['limit_above_40MHz']
    if not x.get('r_diff_60MHz_lower_m'):
        return None, (f'{s["source"]}, the least noisy source at {LIMIT_MIN_ELEVATION_DEG:.0f} deg or higher, gives none '
                      f'({"; ".join(x["reasons"])})' + (f'; {left}' if left else ''))
    return dict({k: x[k] for k in LIMIT_VALUES}, source=s['source'], sources_without_noise_value=unknown,
                r_diff_of_the_hour_confidence=LIMIT_CONFIDENCE), None


def _low_band_excess(per):
    """The low-band excess ratio of one source (design PEEL_QA_IN_V2 3.4): each subband's structure function at the baseline bin
    whose median length is nearest LOW_BAND_EXCESS_AT_M, scaled to REFERENCE_FREQ_HZ by (nu / 60 MHz)^2; the median over the
    subbands LOW_BAND_EXCESS_LOW divided by the median over LOW_BAND_EXCESS_REFERENCE.  A dispersive phase alone gives 1;
    noise that rises faster than nu^-2 toward the low end, or a second source in the beam, gives more.  A diagnostic: nothing
    is removed and there is no threshold.  The number of subbands that entered each median is part of the value."""
    vals, at = {}, {}
    for e in per:
        cv = [b for b in e.get('curve') or [] if _finite(b.get('D')) and _finite(b.get('r_med'))]
        if cv:
            b = min(cv, key=lambda b: abs(b['r_med'] - LOW_BAND_EXCESS_AT_M))
            vals[e['band']] = b['D'] * (e['freq_mean_hz'] / REFERENCE_FREQ_HZ) ** 2
            at[e['band']] = b['r_med']
    lo = [vals[b] for b in LOW_BAND_EXCESS_LOW if b in vals]
    ref = [vals[b] for b in LOW_BAND_EXCESS_REFERENCE if b in vals]
    out = {'ratio': float('nan'), 'n_low_subbands': len(lo), 'n_reference_subbands': len(ref),
           'low_median_60MHz_rad2': float(np.median(lo)) if lo else float('nan'),
           'reference_median_60MHz_rad2': float(np.median(ref)) if ref else float('nan'),
           'D_60MHz_rad2_by_subband': {b: vals[b] for b in LOW_BAND_EXCESS_LOW + LOW_BAND_EXCESS_REFERENCE if b in vals},
           'baseline_m_by_subband': {b: at[b] for b in LOW_BAND_EXCESS_LOW + LOW_BAND_EXCESS_REFERENCE if b in at}}
    if lo and ref and out['reference_median_60MHz_rad2'] > 0:
        out['ratio'] = out['low_median_60MHz_rad2'] / out['reference_median_60MHz_rad2']
    return out


def jupiter_elevation_deg(mjd_s):
    """Jupiter's elevation (deg) at the array at one time (MJD seconds, UTC).  No network: astropy's built-in ephemeris and the
    Earth-orientation table it carries (its age moves the elevation by far less than an arc minute).  The planet's position
    goes to horizontal coordinates directly, never through ICRS (it is a barycentric direction there, not the one seen)."""
    import astropy.units as u
    from astropy.coordinates import AltAz, get_body
    from astropy.time import Time
    from astropy.utils import iers
    from exopipe.common.pipeline_config import OVRO_LOC
    with iers.conf.set_temp('auto_download', False), warnings.catch_warnings():
        warnings.simplefilter('ignore')              # astropy's notes on the range of its Earth-orientation table
        t = Time(mjd_s / 86400.0, format='mjd', scale='utc', location=OVRO_LOC)
        body = get_body('jupiter', t, location=OVRO_LOC)
        return float(body.transform_to(AltAz(obstime=t, location=OVRO_LOC)).alt.to_value(u.deg))


def analyze_source(name, sub, grid, block, enu, third, block_terms=False, window_input=None):
    """One source over the hour's subbands (block_terms: the delay and constant per 10-minute block, the design's version;
    default once per hour).  sub: list (by frequency) of dict(band, nu, x1, xn, x3, Z (A, Tg) complex phasor on
    the grid or None, solved (Tg) bool, solved_fraction, converged_fraction, elevation (Tg), xy_var (A,), present).
    window_input: a dict that receives what the 6-hour window needs of this source: where it was solved (every source, also
    one the hour cannot fit), and from the joint fit on the fitted dT series, the antennas in use, the elevations and each
    subband's phases about the hour mean (float32; for the window's own dispersive admission)."""
    A = enu.shape[0]
    r, th = pair_geometry(enu)
    rec = {'source': name, 'admitted': False, 'reasons': []}
    if window_input is not None:
        window_input.update(solved={x['band']: np.asarray(x['solved'], bool) for x in sub if x['present']})
    solved_fr = {s['band']: s['solved_fraction'] for s in sub}
    rec['solved_fraction_by_subband'] = solved_fr
    rec['converged_fraction_by_subband'] = {s['band']: s['converged_fraction'] for s in sub}
    rec['solved_fraction_min'] = float(min(solved_fr.values())) if solved_fr else 0.0
    # recorded, not used for admission (review 2026-12-08)
    rec['converged_fraction_min'] = float(min(rec['converged_fraction_by_subband'].values())) if sub else 0.0
    el = np.full(len(grid), np.nan)
    if any(s['present'] for s in sub):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)          # snapshots where no subband has the source
            el = np.nanmean(np.array([s['elevation'] for s in sub if s['present']]), axis=0)
    used_t = np.zeros(len(grid), bool)
    for s in sub:
        if s['present']:
            used_t |= s['solved']
    rec['snapshots_used'] = int(used_t.sum())
    if not used_t.any():
        rec['reasons'].append('never solved in this hour')
        rec['above_40MHz'] = {                      # the second fit's own entry and reason (review 2026-12-09)
            'subbands': [x['band'] for x in sub if x['present'] and x['freq_min_hz'] >= SECOND_FIT_ABOVE_HZ],
            'reasons': [f'never solved in this hour in a subband at or above {SECOND_FIT_ABOVE_HZ / 1e6:.0f} MHz'],
            'admitted': False}
        rec['censored_above_40MHz'] = {
            'case': NOT_SOLVED, 'subbands': [], 'subbands_left_out': [], 'subbands_above_floor': [], 'subbands_below_floor': [],
            'subbands_not_measured': [], 'subbands_not_solved': [x['band'] for x in sub if x['freq_min_hz'] >= SECOND_FIT_ABOVE_HZ],
            'reasons': list(rec['above_40MHz']['reasons']), 'admitted': False}
        rec['good_above_40MHz'] = {'tried': False, 'subbands': [], 'subbands_left_out': [], 'left_out_reasons': {}, 'reasons': [],
                                   'admitted': False}
        rec['limit_above_40MHz'] = {'subband': None, 'subbands': [], 'refused': {}, 'by_subband': {},
                                    'reasons': ['never solved in this hour'], 'noise_60MHz_vertical_rad2': None,
                                    'noise_missing_subbands': [], 'elevation_mean_deg': None}
        return rec
    elu = el[used_t]
    rec['elevation_deg'] = {'min': float(np.nanmin(elu)), 'max': float(np.nanmax(elu)), 'mean': float(np.nanmean(elu))}
    m2 = float(np.nanmean(slant_factor_sq(elu)))
    rec['slant_factor_sq_mean'] = m2
    low = [b for b, f in solved_fr.items() if f < MIN_SOLVED_FRACTION]
    if low:
        rec['reasons'].append(f'solved in fewer than {MIN_SOLVED_FRACTION:.0%} of the snapshots in {", ".join(low)}')
    # hour-mean subtraction per subband and antenna
    B = len(sub)
    Tg = len(grid)
    dphi = np.full((B, A, Tg), np.nan)
    wgt = np.zeros((B, A, Tg))
    for i, s in enumerate(sub):
        if not s['present']:
            continue
        Z = np.where(s['solved'][None, :], s['Z'], 0)
        mm = Z.sum(axis=1)
        am = np.abs(mm)
        ok = (np.abs(Z) > 0) & (am > 0)[:, None]
        dphi[i] = np.where(ok, np.angle(Z * np.conj(mm / np.where(am > 0, am, 1.0))[:, None]), np.nan)
        wgt[i] = np.where(ok, np.abs(Z), 0.0)
    # per-subband structure functions (admission; the per-subband curves are kept)
    per = []
    for i, s in enumerate(sub):
        e = {'band': s['band'], 'freq_mean_hz': s['nu']}
        if not s['present']:
            e['reason'] = 'source not in this subband file'
            per.append(e)
            continue
        m = np.isfinite(dphi[i])
        nsol = max(int(s['solved'].sum()), 1)
        use = m.sum(axis=1) >= MIN_ANTENNA_FRACTION * nsol
        D, N = pair_D(np.nan_to_num(dphi[i]), m & use[:, None])
        bins = binned(D, N, r, use)
        fit = fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins])
        d1, d1e = interp_at(bins)
        xy = s['xy_var'][use]
        xy = xy[np.isfinite(xy)]
        e.update(antennas_used=int(use.sum()), longest_bin_m=max((b['r_med'] for b in bins), default=None), D1km_rad2=d1, D1km_err_rad2=d1e,
                 D1km_scaled_60MHz_rad2=d1 * (s['nu'] / REFERENCE_FREQ_HZ) ** 2,
                 floor_rad2=fit.get('noise_floor', float('nan')), fit_ok=bool(fit.get('ok')), fit_reason=fit.get('reason', ''),
                 beta=fit.get('beta', float('nan')), r_diff_m=fit.get('r_diff_m', float('nan')),
                 fit_r_min_m=fit.get('r_fit_min_m', float('nan')), fit_r_max_m=fit.get('r_fit_max_m', float('nan')),
                 xy_phase_var_median_rad2=float(np.median(xy)) if xy.size else float('nan'),
                 xy_implied_floor_rad2=float(np.median(xy)) / 2.0 if xy.size else float('nan'),
                 excess_rad2=(d1 - fit['noise_floor']) if fit.get('ok') and np.isfinite(d1) else float('nan'),
                 curve=_curve(bins, fit if fit.get('ok') else None))
        per.append(e)
    rec['subbands'] = per
    rec['low_band_excess'] = _low_band_excess(per)
    rec['limit_above_40MHz'] = _lower_limit(sub, per, dphi, r, block, m2, el, used_t, grid)

    why, alpha = _dispersive(per, range(len(sub)))
    rec['reasons'].extend(why)
    rec['alpha'] = alpha
    # joint fit across subbands (all present subbands: the primary value)
    present = [i for i, s in enumerate(sub) if s['present']]
    rec['third_order_term'] = False
    iblock = block if block_terms else np.zeros_like(block)    # the blocks of the delay and constant (one for the hour)

    def second(primary=None):
        # the second joint fit, tried on its own admission whatever this fit gives (_second_fit; review 2026-12-09), and where
        # it is refused because the highest subbands hold no signal, the refit without them (_censored_fit)
        a40 = _second_fit(sub, per, dphi, wgt, iblock, r, block, m2, el, used_t, primary)
        rec['censored_above_40MHz'] = _censored_fit(sub, per, a40, dphi, wgt, iblock, r, block, m2, el, used_t)
        rec['good_above_40MHz'] = _good_subbands_fit(sub, per, rec['censored_above_40MHz'], dphi, wgt, iblock, r, block, m2, el, used_t)
        return a40
    if len(present) < 3:
        rec['reasons'].append(f'{len(present)} subbands: too few for the joint fit')
        rec['above_40MHz'] = second()               # it has no more subbands than this fit: its entry says so itself
        return rec
    tf = tec_fit(dphi[present], wgt[present], [sub[i]['x1'] for i in present], [sub[i]['xn'] for i in present],
                 [sub[i]['x3'] for i in present], iblock, third, [sub[i]['freq_min_hz'] < THIRD_ORDER_BELOW_HZ for i in present])
    vT = np.isfinite(tf['dT'])
    use = _antennas_in_use(vT)
    rec['antennas_used'] = int(use.sum())
    if window_input is not None:
        window_input.update(dT=tf['dT'], use=use, elevation=el,
                            dphi={sub[i]['band']: dphi[i].astype(np.float32) for i in present})
    used3 = tf['third'] & use[:, None]
    rec['third_order_term'] = bool(used3.any())
    rec['tec_fit'] = {'instrument_terms': INSTRUMENT_TERMS[bool(block_terms)],
                      'third_order_term': bool(used3.any()), 'third_order_requested': bool(third),
                      'third_order_antennas': int(used3.any(axis=1).sum()),
                      'third_order_fraction_of_antenna_snapshots': float(used3.sum() / max(int((vT & use[:, None]).sum()), 1)),
                      'snapshots_with_dT': int(vT.any(axis=0).sum()),
                      'residual_rms_rad_by_subband': {sub[i]['band']: float(np.sqrt(np.nanmean(tf['residual'][k] ** 2)))
                                                      for k, i in enumerate(present)},
                      'residual_fraction_above_half_pi': float(np.nanmean(np.abs(tf['residual']) > np.pi / 2)),
                      'dT_rms_mtecu': float(np.sqrt(np.nanmean(np.where(use[:, None], tf['dT'], np.nan) ** 2))),
                      'e3_rms_rad_60MHz': (float(np.sqrt(np.nanmean(np.where(used3, tf['e3'], np.nan) ** 2)))
                                           if used3.any() else None)}
    jv = _joint_values(tf['dT'], vT, use, r, block, m2, 'joint fit, all subbands',
                       _delete_block(tf['dT'], vT, r, block, el, used_t))
    same = (present, tf['dT'], vT, use) if not rec['third_order_term'] else None    # this fit, where it is the second one too
    if 'fit' not in jv:
        rec['reasons'].extend(jv['reasons'])
        rec['curve_60MHz'] = jv['curve_60MHz']
        rec['above_40MHz'] = second(same)
        return rec
    fit, bins, blocks = jv.pop('fit'), jv.pop('bins'), jv.pop('blocks')
    rec['reasons'].extend(jv.pop('reasons'))
    rec.update(jv)
    rec['above_40MHz'] = second(same)
    # secondary fits: beta fixed at FIXED_BETA, and elliptical contours
    fitb = fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins], beta_fixed=FIXED_BETA)
    bins2 = _source_curve_D60(np.nan_to_num(tf['dT']), vT, use, r, th=th, angle_bins=True)
    fita = fit_power_law([b['r_med'] for b in bins2], [b['D'] for b in bins2], th=[math.radians(b['th_med']) for b in bins2])
    rb60, _ = rdiff_at(fitb, REFERENCE_FREQ_HZ) if fitb.get('ok') else (float('nan'), None)
    # the anisotropy jackknife and the 10-minute values
    conv = (K_RAD_HZ_PER_TECU * TEC_SCALE / REFERENCE_FREQ_HZ) ** 2
    x = np.where(vT, np.nan_to_num(tf['dT']), 0.0)
    mu = np.divide(x.sum(axis=1), vT.sum(axis=1), out=np.zeros(A), where=vT.sum(axis=1) > 0)
    jq, jpsi, ten = [], [], []
    for k in blocks:
        keep = block != k
        if fita.get('ok'):                      # the delete-one sample as _delete_block makes it: its own antennas in use
            bk2 = _source_curve_D60(np.nan_to_num(tf['dT']), vT & keep[None], _antennas_in_use(vT & keep[None]), r, th=th,
                                    angle_bins=True)
            fk2 = fit_power_law([b['r_med'] for b in bk2], [b['D'] for b in bk2], th=[math.radians(b['th_med']) for b in bk2])
            jq.append(fk2.get('q', float('nan')))
            jpsi.append(fk2.get('psi_deg', float('nan')))
        # the block's own value: D over the block's snapshots, hour mean subtracted
        sel = block == k
        xb = (x - mu[:, None])[:, sel]
        mb = (vT & use[:, None])[:, sel]
        Db, Nb = _pair_D_nocenter(xb, mb)
        dk = interp_at(binned(Db * conv, Nb, r, use))[0]
        m2k = float(np.nanmean(slant_factor_sq(el[sel & used_t]))) if np.any(sel & used_t) else float('nan')
        ten.append({'block': int(k) + 1, 'snapshots': int(sel.sum()), 'D1km_60MHz_slant_rad2': dk,
                    'D1km_60MHz_vertical_rad2': dk / m2k if np.isfinite(m2k) else float('nan')})
    psi_jk = float('nan')
    if jpsi and fita.get('ok'):
        psi_jk = _jackknife([((p - fita['psi_deg'] + 90.0) % 180.0) - 90.0 for p in jpsi])
    # diagnostic (review 2026-12-08): D(1 km) with each antenna's 10-minute-block mean subtracted instead of its hour mean
    mv = vT & use[:, None]
    xk = np.zeros_like(x)
    for k in blocks:
        sel = block == k
        nk = mv[:, sel].sum(axis=1)
        mk = np.divide(np.where(mv[:, sel], x[:, sel], 0.0).sum(axis=1), nk, out=np.zeros(A), where=nk > 0)
        xk[:, sel] = x[:, sel] - mk[:, None]
    Dk, Nk = _pair_D_nocenter(xk, mv)
    d_bm = interp_at(binned(Dk * conv, Nk, r, use))[0]
    # non-dispersive diagnostic: the 10-minute instrumental phase at 60 MHz (only with the per-block terms)
    if block_terms:
        phi_inst = 2 * np.pi * tf['dtau_ns'] * DELAY_SCALE_NS * REFERENCE_FREQ_HZ + tf['dc']
        present_blocks = np.zeros(tf['dc'].shape[1], bool)
        present_blocks[blocks] = True
        Di, Ni = pair_D(phi_inst, np.broadcast_to(present_blocks[None, :], phi_inst.shape) & use[:, None])
        nd_bins = binned(Di, Ni, r, use)
        nd = {'nondispersive_D1km_60MHz_rad2': interp_at(nd_bins)[0], 'nondispersive_curve': _curve(nd_bins)}
    else:
        nd = {'nondispersive_D1km_60MHz_rad2': None, 'nondispersive_curve': [],
              'nondispersive_reason': 'the delay and constant are held once per hour (--block-instrument-terms holds them per '
                                      '10-minute block and gives this diagnostic)'}
    rec.update({
        'admitted': not rec['reasons'],
        'r_diff_60MHz_fixed_beta_slant_m': rb60,
        **{f'{q}_fixed_beta_vertical_m': rdiff_at(fitb, f, m2)[0] if fitb.get('ok') else float('nan') for q, f in SCALES.items()},
        'D1km_60MHz_slant_blockmean_subtracted_rad2': d_bm,
        'D1km_60MHz_vertical_blockmean_subtracted_rad2': d_bm / m2,
        'anisotropy': ({'q': fita['q'], 'q_err_formal': fita['q_err'], 'q_err_jackknife': _jackknife(jq),
                        'psi_deg': fita['psi_deg'], 'psi_err_formal_deg': fita['psi_err_deg'], 'psi_err_jackknife_deg': psi_jk,
                        'beta': fita['beta'], 'r_diff_60MHz_slant_m': fita['r_diff_m'], 'n_bins': fita['n_bins'],
                        'parameters_at_bound': fita['parameters_at_bound']}
                       if fita.get('ok') else {'reason': fita.get('reason', 'fit failed')}),
        'field_angle_deg': None, 'field_angle_reason': FIELD_ANGLE_REASON,
        'tenmin': ten, 'curve_60MHz_angle_bins': _curve(bins2, None),
    })
    rec.update(nd)
    return rec


def _finite(v):
    return v is not None and isinstance(v, (int, float, np.integer, np.floating)) and bool(np.isfinite(v))


def measurement_gate(label, fit, values, jackknife_keys):
    """The conditions under which a fit gives NO MEASUREMENT (review 2026-12-08; objective conditions, no numeric threshold):
    a fitted parameter at a bound of the fit (except the floor at its lower bound, a floor of zero: fit_power_law), a
    jackknife error that is undefined or zero, or a headline value that is not finite.  values: {name: value} of the headline values and their errors; jackknife_keys: the names among them that are
    jackknife errors.  Returns the reasons (empty: measured)."""
    out = []
    if fit.get('bounds_gated'):
        out.append(f'{label}: fitted {"; ".join(fit["bounds_gated"])}')
    jk = [k for k in jackknife_keys if not (_finite(values.get(k)) and values[k] > 0)]
    if jk:
        out.append(f'{label}: jackknife error undefined or zero ({", ".join(jk)})')
    bad = [k for k, v in values.items() if k not in jackknife_keys and not _finite(v)]
    if bad:
        out.append(f'{label}: not finite ({", ".join(bad)})')
    return out


def _widen(out):
    """Add the widened jackknife errors to one fit's values: every raw jackknife error of D(1 km), beta and r_diff (keys
    ..._err_jackknife...) times its quantity's fixed factor (JACKKNIFE_WIDENING), under ..._err_widened_jackknife...;
    the raw value stays under its own key."""
    for k in [k for k in out if '_err_jackknife' in k]:
        for quantity, factor in JACKKNIFE_WIDENING.items():
            if k.startswith(quantity + '_'):
                out[k.replace('_err_jackknife', '_err_widened_jackknife')] = factor * out[k]


def _scale_values(name, value, rel_err, jackknife=None):
    """The keys of one r_diff (name: 'r_diff_60MHz', with _slant or _vertical where a fit has both): its value, its formal error and,
    given its delete-one values, its raw jackknife error."""
    out = {f'{name}_m': value, f'{name}_err_formal_m': value * rel_err}
    return out if jackknife is None else dict(out, **{f'{name}_err_jackknife_m': value * _ln_jackknife(jackknife)})


def _raw_jackknife_keys(d):
    """The 6-hour window's jackknife is over its hours and carries NO widening factor (six samples, no calibration): its
    keys and columns say so (..._err_jackknife_raw...)."""
    return {(k.replace('_err_jackknife', '_err_jackknife_raw') if '_err_jackknife' in k else k): v for k, v in d.items()}


def _antennas_in_use(vT):
    """The antennas that enter the structure function of a fitted dT series: valid in at least MIN_ANTENNA_FRACTION of the
    snapshots in which any antenna has a value.  vT (A, T) bool.  One rule, for an hour's full sample and for every
    delete-one sample of its jackknife."""
    return vT.sum(axis=1) >= MIN_ANTENNA_FRACTION * max(int((vT.any(axis=0)).sum()), 1)


def _delete_block(dT, vT, r, block, elevation, used_t):
    """The delete-one samples of an hour's 10-minute-block jackknife (_joint_values' delete_one).  sample(k) is the hour
    WITHOUT block k, made by the same function as the hour's full value from the remaining snapshots of the fitted dT
    series: the antennas in use are chosen among the remaining snapshots (_antennas_in_use), each antenna's mean is taken
    over them (pair_D), and the mean squared slant factor is that of the remaining snapshots the source was solved in
    (elevation (T,) deg and used_t (T,) bool, as analyze_source takes the hour's).  Returns (the binned D(r) at 60 MHz,
    slant; that mean squared slant factor).  NOT redone per sample: the joint fit across subbands that gives the dT series
    (its delay and constant per antenna, and the hour-mean phase each subband is taken about, are the whole hour's;
    tests/test_diffractive_scale.py measures what that leaves against the whole step run on the remaining snapshots)."""
    x = np.nan_to_num(dT)

    def sample(k):
        keep = block != k
        v = vT & keep[None]
        t = used_t & keep
        m2k = float(np.nanmean(slant_factor_sq(elevation[t]))) if t.any() else float('nan')
        return _source_curve_D60(x, v, _antennas_in_use(v), r), m2k
    return sample


JACKKNIFE_RULE = (
    'Every delete-one value of a jackknife is the value of the remaining data by the same function as the full value '
    '(refactor chat 2026-12-09).  Hourly (delete one 10-minute block; _delete_block): from the remaining snapshots of the '
    "fitted dT series, with the antennas in use chosen among them, each antenna's mean taken over them, and the vertical "
    'values (D(1 km), r_diff) divided by the mean squared slant factor of the remaining snapshots; the joint fit across '
    'subbands that gives the dT series is not redone.  6-hour window (delete one hour; _window_series): the whole window '
    "method on the five remaining hours - their common antennas and subbands, the hour means about the five hours' mean, "
    'the fit of the hour means, the series and its mean squared slant factor.  Combined values: the delete-one value '
    "combines the sources' delete-one values as the full value combines the sources' values; a source without snapshots in "
    'the deleted block keeps its full value.  The admission of a source (its solved fraction and dispersive check) is the '
    "full sample's and is not redone per delete-one sample.  jackknife_delete_one lists the delete-one values and their "
    'slant factors.')


def _joint_values(dT, vT, use, r, block, m2, label, delete_one, widen=True):
    """The headline values of one joint fit: the binned D(r) at 60 MHz (slant) of the fitted dT, its fit, D(1 km) with the
    formal error from the fit's full covariance (the fitted curve's relative error at 1 km) and the jackknife over the
    10-minute blocks, beta, r_diff at the frequencies of SCALES (slant and vertical), the floor; and the gate's reasons.
    delete_one(k): the delete-one sample of block k as (its binned D(r) at 60 MHz, slant; its mean squared slant factor),
    made by the same function as the full sample from the remaining data (JACKKNIFE_RULE: _delete_block for an hour's
    10-minute blocks, _window_source's for the hours of a window); each delete-one value is fitted and taken to the
    vertical as the full value is, with ITS slant factor.  widen: add
    the widened jackknife errors of D(1 km), beta and r_diff (_widen: each raw jackknife times its quantity's factor; the
    hourly values.  The factors are calibrated for an hour's 10-minute blocks, so the 6-hour window, whose blocks are its
    hours, does not carry them)."""
    x = np.nan_to_num(dT)
    bins = _source_curve_D60(x, vT, use, r)
    fit = fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins])
    if not fit.get('ok'):
        return {'reasons': [f'{label}: structure-function fit failed: {fit.get("reason")}'], 'curve_60MHz': _curve(bins)}
    d1 = interp_at(bins)[0]
    dfit, dfit_err = fit_D_at(fit)
    rel_f = dfit_err / dfit if dfit > 0 else float('nan')
    jk = {'D1km': [], 'D1km_vertical': [], 'beta': [], 'r': {q: [] for q in SCALES}, 'curves': {}, 'values': {}}
    blocks = sorted(set(block[vT.any(axis=0)].tolist()))
    for k in blocks:
        bk, m2k = delete_one(k)                      # the remaining data's curve and ITS mean squared slant factor
        jk['curves'][k] = bk
        fk = fit_power_law([b['r_med'] for b in bk], [b['D'] for b in bk])
        okk = bool(fk.get('ok')) and _finite(m2k) and m2k > 0
        dk = interp_at(bk)[0]
        jk['D1km'].append(dk)
        jk['D1km_vertical'].append(dk / m2k if _finite(m2k) and m2k > 0 else float('nan'))
        jk['beta'].append(fk['beta'] if fk.get('ok') else float('nan'))
        for q, f in SCALES.items():
            jk['r'][q].append(rdiff_at(fk, f, m2k)[0] if okk else float('nan'))
        jk['values'][k] = {'slant_factor_sq_mean': m2k, 'D1km_60MHz_slant_rad2': dk,
                           'D1km_60MHz_vertical_rad2': jk['D1km_vertical'][-1], 'beta': jk['beta'][-1],
                           **{f'{q}_vertical_m': v[-1] for q, v in jk['r'].items()}}
    ljd = _ln_jackknife(jk['D1km'])
    ljv = _ln_jackknife(jk['D1km_vertical'])
    fl = fit['noise_floor']
    out = {
        'D1km_60MHz_slant_rad2': d1, 'D1km_60MHz_slant_err_formal_rad2': d1 * rel_f,
        'D1km_60MHz_slant_err_jackknife_rad2': d1 * ljd,
        'D1km_60MHz_vertical_rad2': d1 / m2, 'D1km_60MHz_vertical_err_formal_rad2': d1 / m2 * rel_f,
        'D1km_60MHz_vertical_err_jackknife_rad2': d1 / m2 * ljv,
        'D1km_60MHz_slant_fitted_curve_rad2': dfit,
        'beta': fit['beta'], 'beta_err_formal': fit['beta_err'], 'beta_err_jackknife': _jackknife(jk['beta']),
        'noise_floor_60MHz_rad2': fl, 'fit_rms_log_residual': fit['rms_log_residual'],
        'fit_parameters_at_bound': fit['parameters_at_bound'],
        # the fitted beta depends on the floor and on the baselines the fit used (review 2026-12-08): both recorded
        'fit_r_min_m': fit['r_fit_min_m'], 'fit_r_max_m': fit['r_fit_max_m'], 'fit_n_bins': fit['n_bins'],
        'noise_floor_fraction_of_D1km': fl / d1 if np.isfinite(d1) and d1 > 0 else float('nan'),
        'D1km_60MHz_slant_minus_floor_rad2': d1 - fl, 'D1km_60MHz_vertical_minus_floor_rad2': (d1 - fl) / m2,
        'jackknife_blocks': len(blocks), 'curve_60MHz': _curve(bins, fit),
        'jackknife_curves_60MHz': {int(k) + 1: [{x_: b[x_] for x_ in ('r_lo', 'r_hi', 'r_med', 'n_pairs', 'D', 'D_err')}
                                                for b in v] for k, v in jk['curves'].items()},
        # each delete-one value, of the remaining data by the same function as the full value (JACKKNIFE_RULE)
        'jackknife_delete_one': {int(k) + 1: v for k, v in jk['values'].items()},
    }
    for q, f in SCALES.items():
        out.update(_scale_values(f'{q}_slant', *rdiff_at(fit, f)))
        out.update(_scale_values(f'{q}_vertical', *rdiff_at(fit, f, m2), jk['r'][q]))
    head = ['D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
            'beta', 'beta_err_formal', 'beta_err_jackknife', *_keys('{}_vertical_m', '{}_vertical_err_formal_m', '{}_vertical_err_jackknife_m'),
            'noise_floor_60MHz_rad2']
    out['reasons'] = measurement_gate(label, fit, {k: out[k] for k in head}, [k for k in head if 'jackknife' in k])
    if widen:
        _widen(out)
    out.update(fit=fit, bins=bins, blocks=blocks)
    return out


def _keys(*forms, scales=SCALES):
    """The names of the keys or columns of every r_diff, those of one frequency together: _keys('{}_m', '{}_err_formal_m')."""
    return [k.format(q) for q in scales for k in forms]


def _pair_D_nocenter(x, m):
    mf = m.astype(float)
    xc = np.where(m, x, 0.0)
    s2 = (xc ** 2) @ mf.T
    X = xc @ xc.T
    N = mf @ mf.T
    with np.errstate(invalid='ignore', divide='ignore'):
        return (s2 + s2.T - 2 * X) / N, N


def combine_sources(srcs, label='combined fit, all subbands', secondary=False, widen=True):
    """The hour's combined value over admitted sources: geometric mean of the vertical curves (bins present for every source),
    fitted; D(1 km) as the geometric mean of the sources' values; jackknife over the blocks the same way: the delete-one
    value of block k is the same combination of the sources' delete-one samples (JACKKNIFE_RULE: each source's delete-one
    curve over ITS delete-one slant factor, D(1 km) as the geometric mean of the sources' delete-one values; a source
    without snapshots in block k keeps all its data when the block is deleted, so its full curve and value enter).  The
    combined fit passes measurement_gate or the hour is 'no measurement' ('reasons').  secondary: the second fit's values
    only (no 10-minute values, anisotropy or fixed-beta fit).  widen: add the widened jackknife errors (_widen)."""
    ok = [s for s in srcs if s.get('admitted') and _finite(s.get('D1km_60MHz_vertical_rad2'))]
    out = {'n_sources': len(ok), 'sources': [s['source'] for s in ok], 'reasons': []}
    if not ok:
        out['reasons'].append('no admitted source')
        return out

    def comb_curve(curves, m2s):
        keyed = [{round(b['r_lo'], 6): b for b in c} for c in curves]
        common = sorted(set.intersection(*[set(k) for k in keyed]))
        rows = []
        for k in common:
            ds = [kd[k]['D'] / m2 for kd, m2 in zip(keyed, m2s)]
            if min(ds) <= 0:
                continue
            rmed = math.exp(np.mean([math.log(kd[k]['r_med']) for kd in keyed]))
            rel = math.sqrt(sum((kd[k]['D_err'] / kd[k]['D']) ** 2 for kd in keyed)) / len(keyed)
            dg = math.exp(np.mean(np.log(ds)))
            rows.append(dict(r_lo=keyed[0][k]['r_lo'], r_hi=keyed[0][k]['r_hi'], r_med=rmed, n_pairs=min(kd[k]['n_pairs'] for kd in keyed),
                             D=dg, D_err=dg * rel))
        return rows

    m2s = [s['slant_factor_sq_mean'] for s in ok]
    curve = comb_curve([s['curve_60MHz'] for s in ok], m2s)
    fit = fit_power_law([b['r_med'] for b in curve], [b['D'] for b in curve])
    d = [s['D1km_60MHz_vertical_rad2'] for s in ok]
    dcomb = math.exp(np.mean(np.log(d)))
    rel_f = math.sqrt(sum((s['D1km_60MHz_vertical_err_formal_rad2'] / s['D1km_60MHz_vertical_rad2']) ** 2 for s in ok)) / len(ok)
    blocks = sorted(set.union(*[set(s['jackknife_curves_60MHz']) for s in ok]))
    jd, jb, jr = [], [], {q: [] for q in SCALES}
    for k in blocks:
        # each source's sample without block k: its delete-one curve, slant factor and value, or - without snapshots in
        # that block - its full ones
        one = [(s['jackknife_curves_60MHz'][k], s['jackknife_delete_one'][k]['slant_factor_sq_mean'],
                s['jackknife_delete_one'][k]['D1km_60MHz_vertical_rad2']) if k in s['jackknife_curves_60MHz']
               else (s['curve_60MHz'], s['slant_factor_sq_mean'], s['D1km_60MHz_vertical_rad2']) for s in ok]
        dk = [x[2] for x in one]
        good = all(_finite(x[1]) and x[1] > 0 for x in one)
        ck = comb_curve([x[0] for x in one], [x[1] for x in one]) if good else []
        fk = fit_power_law([b['r_med'] for b in ck], [b['D'] for b in ck]) if ck else {'ok': False}
        jd.append(math.exp(np.mean(np.log(dk))) if all(_finite(v) and v > 0 for v in dk) else float('nan'))
        jb.append(fk['beta'] if fk.get('ok') else float('nan'))
        for q, f in SCALES.items():
            jr[q].append(rdiff_at(fk, f)[0] if fk.get('ok') else float('nan'))
    dmf = [s.get('D1km_60MHz_vertical_minus_floor_rad2', float('nan')) for s in ok]
    dmf_comb = (math.exp(np.mean(np.log(dmf))) if all(np.isfinite(x) and x > 0 for x in dmf) else float('nan'))
    out.update({'D1km_60MHz_vertical_rad2': dcomb, 'D1km_60MHz_vertical_minus_floor_rad2': dmf_comb,
                'D1km_60MHz_vertical_err_formal_rad2': dcomb * rel_f,
                'D1km_60MHz_vertical_err_jackknife_rad2': dcomb * _ln_jackknife(jd), 'jackknife_blocks': len(blocks),
                # each delete-one value of the combination (JACKKNIFE_RULE)
                'jackknife_delete_one': {k: {'D1km_60MHz_vertical_rad2': jd[i], 'beta': jb[i], **{f'{q}_m': v[i] for q, v in jr.items()}}
                                         for i, k in enumerate(blocks)},
                'curve_60MHz_vertical': _curve(curve, fit if fit.get('ok') else None)})
    if fit.get('ok'):
        for q, f in SCALES.items():
            out.update(_scale_values(q, *rdiff_at(fit, f), jr[q]))
        out.update({'beta': fit['beta'], 'beta_err_formal': fit['beta_err'], 'beta_err_jackknife': _jackknife(jb),
                    'noise_floor_60MHz_vertical_rad2': fit['noise_floor'], 'fit_rms_log_residual': fit['rms_log_residual'],
                    'fit_parameters_at_bound': fit['parameters_at_bound'], 'fit_r_min_m': fit['r_fit_min_m'],
                    'fit_r_max_m': fit['r_fit_max_m'], 'fit_n_bins': fit['n_bins'],
                    'noise_floor_fraction_of_D1km': fit['noise_floor'] / dcomb if dcomb > 0 else float('nan')})
    else:
        out['fit_reason'] = fit.get('reason')
        out['reasons'].append(f'{label}: fit failed: {fit.get("reason")}')
    if widen:
        _widen(out)
    head = ['D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
            'beta', 'beta_err_formal', 'beta_err_jackknife', *_keys('{}_m', '{}_err_formal_m', '{}_err_jackknife_m'),
            'noise_floor_60MHz_vertical_rad2']
    out['reasons'] += measurement_gate(label, fit if fit.get('ok') else {}, {k: out.get(k) for k in head},
                                       [k for k in head if 'jackknife' in k])
    if secondary:
        return out
    big = max(ok, key=lambda s: s['D1km_60MHz_vertical_rad2'])
    out['D1km_60MHz_vertical_largest'] = {'source': big['source'], 'value_rad2': big['D1km_60MHz_vertical_rad2']}
    bm = [s.get('D1km_60MHz_vertical_blockmean_subtracted_rad2', float('nan')) for s in ok]
    out['D1km_60MHz_vertical_blockmean_subtracted_rad2'] = (math.exp(np.mean(np.log(bm))) if all(_finite(x) and x > 0 for x in bm)
                                                            else float('nan'))
    fitb = fit_power_law([b['r_med'] for b in curve], [b['D'] for b in curve], beta_fixed=FIXED_BETA)
    if fitb.get('ok'):
        out.update({f'{q}_fixed_beta_m': rdiff_at(fitb, f)[0] for q, f in SCALES.items()})
    ten = []
    for k in range(1, 7):
        v = [t['D1km_60MHz_vertical_rad2'] for s in ok for t in s['tenmin'] if t['block'] == k and np.isfinite(t['D1km_60MHz_vertical_rad2'])
             and t['D1km_60MHz_vertical_rad2'] > 0]
        ten.append(math.exp(np.mean(np.log(v))) if len(v) == len(ok) else float('nan'))
    out['tenmin_D1km_60MHz_vertical_rad2'] = ten
    out['anisotropy_by_source'] = {s['source']: s.get('anisotropy') for s in ok}
    return out


def exclusion_status(lst, date, bands, decisions=None, skip=False):
    """Each subband's and the hour's (Full) exclusion status under data_decisions.csv (core.exclusions, default scope)."""
    if skip:
        return {'checked': False, 'reason': '--no-exclusions given'}
    from exopipe.phase3.core import exclusions as ex
    try:
        e = ex.Exclusions(path=decisions) if decisions else ex.Exclusions()
    except Exception as err:
        _refuse(f'exclusion list unreadable ({err}); give --decisions CSV, or --no-exclusions outside the pipeline')
    return {'checked': True, 'fingerprint': e.fingerprint(), 'excluded_subbands': [b for b in bands if e.is_excluded(lst, b, date)],
            'hour_excluded_full': bool(e.is_excluded(lst, 'Full', date)),
            'note': 'an excluded subband is left out of the fits, its reduced product is kept; an hour excluded as a whole (Full) '
                    'is fitted from its other subbands and marked'}


# The hour's headline (_headline): which fit it is ...
HEADLINE_FIT = 'subbands above 40 MHz'
HEADLINE_FIT_CENSORED = 'subbands above 40 MHz without the highest ones, which are below the noise floor'
HEADLINE_FIT_GOOD = 'good subbands above 40 MHz, without the bad ones'
# ... and its status
MEASURED = 'measured'
MEASURED_CENSORED = 'measured, highest subbands below the noise floor'
MEASURED_GOOD = 'measured, bad subbands left out'
MEASURED_ALL = (MEASURED, MEASURED_CENSORED, MEASURED_GOOD)          # every status of an hour with a measured value ...
REFITS = (MEASURED_CENSORED, MEASURED_GOOD)                          # ... and those whose fit leaves out subbands the hour has
NO_MEASUREMENT = 'no measurement'
NO_MEASUREMENT_DATA_PROBLEM = 'no measurement: data problem'
LOWER_LIMIT = 'lower limit'                  # no measured value, but a limit (_hour_limit): never counted as a measurement


def headline_values(scales=SCALES):
    """The values of a combination (combine_sources) that the headline quotes; ``scales``: those of an earlier record (scales_of)."""
    return ['D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
            'D1km_60MHz_vertical_err_widened_jackknife_rad2', 'D1km_60MHz_vertical_minus_floor_rad2',
            'beta', 'beta_err_formal', 'beta_err_jackknife', 'beta_err_widened_jackknife',
            *_keys('{}_m', '{}_err_formal_m', '{}_err_jackknife_m', '{}_err_widened_jackknife_m', scales=scales),
            'noise_floor_60MHz_vertical_rad2', 'noise_floor_fraction_of_D1km', 'jackknife_blocks']


HEADLINE_VALUES = headline_values()
# what the headline keeps of the limit (_hour_limit), and which of its scales are longer than the array
LIMIT_VALUES = ['subband', 'elevation_mean_deg', 'read_at_m', 'D1km_60MHz_vertical_with_noise_rad2', 'ln_err_widened_jackknife',
                'D1km_60MHz_vertical_upper_rad2', *_keys('{}_lower_m'), 'minutes_used', 'noise_60MHz_vertical_rad2']
EXTRAPOLATED = {f'{q}_extrapolated': (f'{q}_m', f'{q}_lower_m') for q in SCALES}


def extrapolated(r_m):
    """Whether a diffractive scale is longer than the array's longest baselines: it is then the fitted (for a limit, the
    steepest) power law carried beyond the measured separations.  None without a value."""
    return None if r_m is None or not np.isfinite(r_m) else bool(r_m > BIN_MAX_M)


def _extrapolated_columns(columns):
    """{the mark's column: the scale's column} for every measured diffractive scale among the columns of a table: r_diff_60MHz_m has
    r_diff_60MHz_extrapolated, r_diff_60MHz_vertical_above40MHz_m has r_diff_60MHz_vertical_above40MHz_extrapolated.  (The
    headline's have their marks in the record: EXTRAPOLATED.)"""
    return {k[:-len('m')] + 'extrapolated': k for k in columns
            if k.startswith(('r_diff_', 'limit_r_diff_')) and k.endswith('_m') and '_err_' not in k}


EXTRAPOLATED_TEXT = f' (extrapolated: longer than the array, {BIN_MAX_M / 1e3:.1f} km)'


def _above_40mhz_entry(s):
    """The entry of a source that speaks for it above 40 MHz: the refit without its highest subbands where these are below the
    noise floor, the fit of its good subbands where others are bad and enough are left for a fit, else the fit above 40 MHz itself."""
    cens, good = s['censored_above_40MHz'], s['good_above_40MHz']
    return cens if cens['case'] == CENSORED else good if len(good['subbands']) >= 3 else s['above_40MHz']


def _reasons_above_40mhz(s):
    """Why a source has no value above 40 MHz: the reasons of the entry that speaks for it.  Where the noise-floor test found a
    data problem or a source that is not solved, its reasons (_censored_fit) stand in the place of that entry's one sentence on
    the floor, which does not tell a subband below its floor from one that is not measured or not solved; and with a data problem
    the reasons why its good subbands give no value either (_good_subbands_fit)."""
    own, cens = _above_40mhz_entry(s)['reasons'], s['censored_above_40MHz']
    if cens['case'] in (DATA_PROBLEM, NOT_SOLVED):
        own = cens['reasons'] + [x for x in own if x not in cens['reasons'] and 'the floor is not positive' not in x]
        own += [x for x in s['good_above_40MHz']['reasons'] if x not in own]
    return own or ['not admitted']


def needs_limit_beside(h):
    """Whether the error of a headline's measured r_diff(60 MHz) exceeds LIMIT_BESIDE_ABOVE_ERROR of the value."""
    return (h['r_diff_60MHz_err_widened_jackknife_m'] or 0.0) > LIMIT_BESIDE_ABOVE_ERROR * h['r_diff_60MHz_m']


def _headline(sources, comb40, combc, combg):
    """The hour's headline (Gregg 2026-12-22, design PEEL_QA_IN_V2 3.1 and 3.3): its value is the combined fit above 40 MHz
    (comb40).  Only when NO source is admitted in that fit does the headline come from the sources refitted without their
    highest subbands (combc, _censored_fit), and only when there is none of these either from the sources fitted in their good
    subbands (combg, _good_subbands_fit): the three are never mixed.  left_out_reasons names, per source, the subbands that the fit
    leaves out and what is wrong with each.  Without a value the
    status is 'lower limit' when a source gives one (_hour_limit; lower_limit holds it, and no_value_status and reasons say why there is
    no measurement; the value keys stay None, so nothing that averages or ranks hours can take a limit for a measurement).
    A value whose error of r_diff(60 MHz) exceeds LIMIT_BESIDE_ABOVE_ERROR of it has the hour's limit in limit_beside_value (or in
    no_limit_reason why there is none): the value alone would then say less than the limit does.
    no_value_status, which is the status of an hour without a limit, is 'no measurement: data problem' when the noise-floor
    test of a source fails in a way that a quiet screen does not explain, or a source is not solved in some of its subbands,
    and the subbands are named; else 'no measurement', with each source's own reasons.  Every key is there in every hour: a
    value that does not exist is None (null in the record).  The record's 'status' is this status (analyze_hour)."""
    c, fit, status = comb40, HEADLINE_FIT, MEASURED
    if not comb40['n_sources'] and combc['n_sources']:
        c, fit, status = combc, HEADLINE_FIT_CENSORED, MEASURED_CENSORED
    elif not comb40['n_sources'] and combg['n_sources']:
        c, fit, status = combg, HEADLINE_FIT_GOOD, MEASURED_GOOD
    by = {s['source']: s for s in sources}
    used = {n: _above_40mhz_entry(by[n]) for n in c['sources']}
    out = {'status': status, 'fit': fit, 'sources': list(c['sources']),
           'subbands': {n: e['subbands'] for n, e in used.items()},
           'subbands_left_out': {n: e.get('subbands_left_out', []) for n, e in used.items()},
           'left_out_reasons': {n: e.get('left_out_reasons') or {b: BELOW_FLOOR for b in e.get('subbands_left_out', [])}
                                for n, e in used.items()},
           **dict.fromkeys(HEADLINE_VALUES), **dict.fromkeys(EXTRAPOLATED), 'lower_limit': None, 'no_limit_reason': None,
           'no_value_status': None, 'limit_beside_value': None,
           'data_problem_subbands': {}, 'reasons': {}}
    if c['n_sources'] and not c['reasons']:
        out.update({k: c.get(k) for k in HEADLINE_VALUES})
        out.update({k: extrapolated(out[v]) for k, (v, _) in EXTRAPOLATED.items()})
        if needs_limit_beside(out):
            out['limit_beside_value'], out['no_limit_reason'] = _hour_limit(sources)
        return out
    bad = {n: s['censored_above_40MHz'] for n, s in by.items() if s['censored_above_40MHz']['case'] == DATA_PROBLEM}
    none = NO_MEASUREMENT_DATA_PROBLEM if bad and not c['n_sources'] else NO_MEASUREMENT
    limit, no_limit = _hour_limit(sources)
    if limit:
        out.update({k: extrapolated(limit[v]) for k, (_, v) in EXTRAPOLATED.items()})
    out.update(status=LOWER_LIMIT if limit else none, no_value_status=none, lower_limit=limit, no_limit_reason=no_limit, fit=None,
               data_problem_subbands={n: e['subbands_below_floor'] + e['subbands_not_measured'] + e['subbands_not_solved']
                                      for n, e in bad.items()},
               reasons={n: _reasons_above_40mhz(s) for n, s in by.items() if n not in c['sources']})
    if c['n_sources']:                            # admitted sources, but their combined fit failed the gate
        out['reasons']['combined'] = c['reasons']
    return out


def headline_text(rec):
    """The headline's status in one line (the record's 'status_text').  With a value: how many subbands the fit of each source
    has, in an ordinary fit and in a refit alike, and in a refit the subbands left out; without one: the limit, where there is one,
    and why there is no measurement, with the subbands at fault.  Either way it says in which subbands above 40 MHz the outer antennas
    are missing (_outer_antennas_missing)."""
    return _headline_words(rec) + _outer_text(rec)


def _outer_text(rec):
    high = {x['band'] for x in rec['subbands'] if x['freq_min_hz'] >= SECOND_FIT_ABOVE_HZ}
    out = {b: m for b, m in rec['outer_antennas_missing'].items() if b in high}
    return f'; outer antennas missing in {", ".join(out)} (longest baselines {max(out.values()):.0f} m)' if out else ''


def _headline_words(rec):
    h = rec['headline']
    if h['fit']:
        return h['status'] + ' (subbands above 40 MHz: ' + '; '.join(
            f'{n} {len(b)}' + (f', left out {", ".join(h["subbands_left_out"][n])}' if h['subbands_left_out'][n] else '')
            for n, b in h['subbands'].items()) + ')'
    named = '; '.join(f'{n}: {", ".join(b)}' for n, b in h['data_problem_subbands'].items() if b)
    why = (h['no_value_status'] or h['status']) + (f' (failing: {named})' if named else '')
    x = h['lower_limit']
    if not x:
        return why + (f'; no lower limit: {h["no_limit_reason"]}' if h.get('no_limit_reason') else '')
    at = '' if x['read_at_m'] == D_AT_M else f', from D at {x["read_at_m"]:.0f} m carried to 1 km with slope {LIMIT_SLOPE:g}'
    left = x['sources_without_noise_value']
    return (f'{h["status"]}: r_diff(60 MHz) at least {x["r_diff_60MHz_lower_m"]:,.0f} m toward {x["source"]}'
            f'{EXTRAPOLATED_TEXT if h["r_diff_60MHz_extrapolated"] else ""}{at}; {why}'
            + (f'; not compared, no XX - YY noise value: {", ".join(left)}' if left else ''))


def analyze_hour(reduced, enu=None, pos_prov=None, excl=None, third_order=False, block_instrument_terms=False,
                 refused_subbands=None, window_input=None):
    """The hour record from its reduced products (one per subband).  third_order: fit the nu^-3 term (the --third-order
    option, for study; off by default after review 2026-12-08: on two real hours the fitted term was 0.21-0.23 rad rms at
    60 MHz and raised the floor 11-14 fold; tec_fit says where it enters).  block_instrument_terms: the delay and constant per
    10-minute block (the design's version; default once per hour).  refused_subbands: the band-hours left out after a refused
    reduction ({band, input, reason}), recorded.  window_input: a dict that receives what the night's 6-hour windows need of
    this hour (night_windows): per source the fitted dT series, per subband the hour-mean phasors and the calibration
    tables.  excl: exclusion_status; its excluded subbands are left out here, so out of the windows too."""
    if not reduced:
        _refuse('no reduced products for the hour')
    dates = {r['date'] for r in reduced}
    lsts = {r['lst'] for r in reduced}
    if len(dates) != 1 or len(lsts) != 1:
        _refuse(f'reduced products of more than one hour: dates {sorted(dates)}, LSTs {sorted(lsts)}')
    bands = [r['band'] for r in reduced]
    if len(set(bands)) != len(bands):
        _refuse(f'a subband given twice: {bands}')
    date, lst = dates.pop(), lsts.pop()
    left_out = [b for b in bands if b in (excl or {}).get('excluded_subbands', ())]
    reduced = [r for r in reduced if r['band'] not in left_out]
    if not reduced:
        _refuse(f'every measured subband of LST {lst} {date} is excluded by data_decisions.csv ({", ".join(left_out)}): no fit')
    bands = [r['band'] for r in reduced]
    ai0 = reduced[0]['arrays']['antenna_indices']
    for r in reduced[1:]:
        if not np.array_equal(r['arrays']['antenna_indices'], ai0):
            _refuse(f'{r["path"]}: antenna indices differ from {reduced[0]["path"]}')
    if enu is None:
        enu = reduced[0]['arrays']['positions_enu_m']
        for r in reduced[1:]:
            if np.max(np.abs(r['arrays']['positions_enu_m'] - enu)) > 1e-3:
                _refuse(f'{r["path"]}: antenna positions differ from {reduced[0]["path"]} by more than 1 mm (give --positions)')
        pos_prov = reduced[0]['prov'].get('antenna_positions')
    elif enu.shape != (len(ai0), 3):
        _refuse(f'positions for {enu.shape[0]} antennas, the products have {len(ai0)}')
    reduced = sorted(reduced, key=lambda r: float(np.nanmean(r['arrays']['frequencies_hz'])))
    grid, idx = time_grid([r['arrays']['times_mjd_seconds'] for r in reduced])
    block, outside, slot_prov = block_index(grid, lst, date)
    third = bool(third_order)
    names = []
    for r in reduced:
        for n in r['names']:
            if n not in names:
                names.append(n)
    A = len(ai0)
    sources = []
    kept = {}
    for name in names:
        sub = []
        for r, ix in zip(reduced, idx):
            a = r['arrays']
            e = {'band': r['band'], 'present': name in r['names'], 'freq_min_hz': float(np.min(a['frequencies_hz']))}
            T = len(a['times_mjd_seconds'])
            if e['present']:
                s = r['names'].index(name)
                Z = np.zeros((A, len(grid)), complex)
                Z[:, ix] = a['phasor'][s]
                sol = np.zeros(len(grid), bool)
                sol[ix] = a['solved'][s]
                elv = np.full(len(grid), np.nan)
                elv[ix] = a['elevation_deg'][s]
                e.update(Z=Z, solved=sol, elevation=elv, solved_fraction=float(a['solved'][s].sum()) / T,
                         converged_fraction=float(a['converged'][s].sum()) / T, xy_var=a['xy_var'][s].astype(float),
                         nu=float(a['freq_mean_hz'][s]), x1=float(a['inv_freq_mean'][s]), xn=float(a['freq_mean_hz'][s]),
                         x3=float(a['inv_freq3_mean'][s]))
                if not np.isfinite(e['nu']):
                    e['present'] = False
            if not e['present']:
                e.update(solved_fraction=0.0, converged_fraction=0.0, solved=np.zeros(len(grid), bool),
                         nu=float(np.mean(a['frequencies_hz'])))
            sub.append(e)
        kept[name] = {}
        sources.append(analyze_source(name, sub, grid, block, enu, third, bool(block_instrument_terms), kept[name]))
        kept[name].update(admitted=bool(sources[-1].get('admitted')), reasons=list(sources[-1]['reasons']))
    comb = combine_sources(sources)
    a40 = [dict(s['above_40MHz'], source=s['source'], slant_factor_sq_mean=s.get('slant_factor_sq_mean', float('nan')))
           for s in sources]
    comb40 = combine_sources(a40, 'combined fit, subbands above 40 MHz', secondary=True)
    comb40['status'] = 'measured' if comb40['n_sources'] and not comb40['reasons'] else 'no measurement'
    if comb40['status'] != 'measured':
        # each source's reasons are the SECOND fit's own, never the all-subband fit's (review 2026-12-09)
        comb40['no_measurement_reasons'] = {s['source']: s['above_40MHz']['reasons'] or ['not admitted'] for s in sources}
        if comb40['n_sources']:
            comb40['no_measurement_reasons']['combined'] = comb40['reasons']
    cens = [dict(s['censored_above_40MHz'], source=s['source'], slant_factor_sq_mean=s.get('slant_factor_sq_mean', float('nan')))
            for s in sources]
    combc = combine_sources(cens, 'combined fit, highest subbands left out', secondary=True)
    good = [dict(s['good_above_40MHz'], source=s['source'], slant_factor_sq_mean=s.get('slant_factor_sq_mean', float('nan')))
            for s in sources]
    combg = combine_sources(good, 'combined fit, bad subbands left out', secondary=True)
    dt = float(np.median(np.diff(grid))) if len(grid) > 1 else 10.031
    rec = {'record': 'ionospheric diffractive scale, one hour', 'schema': RECORD_SCHEMA, 'created_utc': _utcnow(),
           'code': _code_version(fit=True), 'settings': _settings(fit=True), 'name_fields': NAME_FIELDS, 'date': date, 'lst': lst,
           'utc_start': _mjds_to_iso(grid[0] - dt / 2), 'utc_end': _mjds_to_iso(grid[-1] + dt / 2), 'n_snapshots': int(len(grid)),
           'ten_minute_slots': slot_prov, 'instrument_terms': INSTRUMENT_TERMS[bool(block_instrument_terms)],
           'refused_subbands': list(refused_subbands or []), 'third_order_requested': third,
           'third_order_term': any(s.get('third_order_term') for s in sources),
           'subbands': [{'band': r['band'], 'freq_min_hz': float(np.min(r['arrays']['frequencies_hz'])),
                         'freq_max_hz': float(np.max(r['arrays']['frequencies_hz'])), 'n_channels': int(len(r['arrays']['frequencies_hz'])),
                         'n_snapshots': int(len(r['arrays']['times_mjd_seconds'])), 'reduced_file': r['path'],
                         'reduced_sha256': r['sha256'], 'input_file': r['prov']['input']['path'],
                         'input_sha256': r['prov']['input']['sha256'], 'bandpass_table': r['prov'].get('bandpass_table')}
                        for r in reduced],
           'peel_settings': reduced[0]['prov'].get('peel_settings'), 'antenna_positions': pos_prov,
           'exclusion': excl or {'checked': False, 'reason': 'not requested'},
           'field_angle_reason': FIELD_ANGLE_REASON,
           'scale_definition': SCALE_DEFINITION,
           'jackknife_widening': {
               'factors': dict(JACKKNIFE_WIDENING), 'calibration': JACKKNIFE_CALIBRATION,
               'applies_to': '..._err_widened_jackknife... = factor x ..._err_jackknife..., the raw delete-one jackknife over '
                             'the 10-minute blocks (kept beside it, with the formal error), for D(1 km), beta and r_diff at '
                             'each frequency, wherever an hourly value carries a jackknife error: per source and combined, in '
                             'the fit over all subbands, in the second fit and in the refit of censored hours '
                             '(jackknife_blocks says how many blocks an hour had)',
               'calibration_covers': JACKKNIFE_CALIBRATION_COVERS,
               'delete_one_values': JACKKNIFE_RULE,
               'not_covered': "the factors widen the jackknife to the scatter of an estimate about this fit's value for the "
                              "screen's expected curve with the hour's noise floor; the fitted beta moves down as the floor "
                              'rises (and r_diff with it), and against the slope a noise-free measurement would give the '
                              'widened errors of beta and r_diff cover in well under 68% of the synthetic hours (the '
                              "calibration file's against_noise_free_fit and whole_step_check)"},
           'censored_refit': {
               'minimum_subbands': REFIT_MIN_SUBBANDS, 'calibration': CENSORED_CALIBRATION,
               'alpha_test': f'refused when the excess falls more slowly than nu^{ALPHA_EXPECTED + ALPHA_TOLERANCE:.1f} over the '
                             'subbands used; a faster fall does not refuse it (_censored_fit).  This one-sided test was chosen '
                             'after the first synthetic results (564 hours, 2026-12-22), in which the two-sided test of the '
                             'other fits refused 97% of the refits; the design does not name an alpha test for a refit',
               'found': CENSORED_CALIBRATION_FOUND},
           'good_subbands_fit': {
               'minimum_subbands': REFIT_MIN_SUBBANDS, 'minimum_subbands_where_outer_antennas_are_missing': REFIT_MIN_SUBBANDS_NO_OUTER,
               'most_bad_subbands': MAX_BAD_SUBBANDS, 'alpha_test': 'that of the fit over all subbands above 40 MHz, both sides',
               'check': GOOD_SUBBANDS_CHECK, 'found': GOOD_SUBBANDS_FOUND}}
    from exopipe.common import config as cfg
    rec['subbands_missing'] = [b for b in cfg.ALL_SUBBANDS if b not in bands + left_out]
    rec['subbands_excluded'] = left_out
    rec['combined'] = comb
    rec['combined_above_40MHz'] = comb40
    rec['combined_censored_above_40MHz'] = combc
    rec['combined_good_above_40MHz'] = combg
    rec['outer_antennas_missing'] = _outer_antennas_missing(sources)
    rec['headline'] = _headline(sources, comb40, combc, combg)
    # the diagnostic of the low subbands for the headline's first source, with the two elevations it may depend on
    rec['jupiter_elevation_deg'] = jupiter_elevation_deg(0.5 * (grid[0] + grid[-1]))
    first = next((s for s in sources if s['source'] in rec['headline']['sources']), None)
    rec['low_band_excess'] = dict({'source': None, 'reason': 'no source is admitted in the headline fit'} if first is None else
                                  dict(first['low_band_excess'], source=first['source'],
                                       source_elevation_deg=first['elevation_deg']['mean']),
                                  jupiter_elevation_deg=rec['jupiter_elevation_deg'])
    rec['sources'] = sources
    # the hour's status is the headline's (design PEEL_QA_IN_V2 3.1); the fit over all subbands has its own beside it
    rec['status'], rec['status_text'] = rec['headline']['status'], headline_text(rec)
    if not rec['headline']['fit']:
        rec['no_measurement_reasons'] = rec['headline']['reasons']
    if comb['n_sources'] and not comb['reasons']:
        rec['status_all_subbands'] = 'measured'
    else:
        rec['status_all_subbands'] = 'no measurement'
        rec['no_measurement_reasons_all_subbands'] = {s['source']: s['reasons'] or ['not admitted'] for s in sources}
        if comb['n_sources']:                     # admitted sources, but the combined fit failed the gate
            rec['no_measurement_reasons_all_subbands']['combined'] = comb['reasons']
    if window_input is not None:
        window_input.update(
            date=date, lst=lst, grid=grid, enu=enu, antenna_indices=np.asarray(ai0), sources=kept, status=rec['status'],
            status_all_subbands=rec['status_all_subbands'], utc_start=rec['utc_start'], utc_end=rec['utc_end'],
            subbands={r['band']: {'frequencies_hz': np.asarray(r['arrays']['frequencies_hz'], float), 'names': r['names'],
                                  'n_snapshots': int(len(r['arrays']['times_mjd_seconds'])),
                                  'hour_mean': r['arrays'].get('hour_mean_phasor'),
                                  'bandpass_table': r['prov'].get('bandpass_table'), 'xy_table': r['prov'].get('xy_table'),
                                  'reduced_file': r['path'], 'reduced_sha256': r['sha256']} for r in reduced})
    return rec


# =================================================================================================================================
# step 3: the night's 6-hour windows (Gregg 2026-12-08: "a per-night 6-hour-window value beside the hourly ones")
# =================================================================================================================================
WINDOW_RULE = (
    f"A night is the hours that carry one date (the date in the products' names); hours on either side of a date change are "
    f"not joined.  A night's windows are made of the hours one run fitted, in time order.  An hour continues the run of contiguous hours "
    f"of the hour before it when its first snapshot follows that hour's last one by no more than {WINDOW_MAX_GAP_S:.0f} s; a "
    f'missing or refused hour, or a gap longer than that, ends the run.  Each run is cut from its start into windows of '
    f'{WINDOW_HOURS} hours that do not overlap; the hours left at the end of a run (fewer than {WINDOW_HOURS}) are in no '
    f"window and say so.  A short hour at the night's edge is an hour like any other (the window record gives each hour's "
    f'snapshot count).')


def plan_windows(hours):
    """Which hours of a night form its windows (WINDOW_RULE).  hours: [{'lst', 't_first', 't_last'}], the first and last
    snapshot time (MJD seconds) of each hour fitted by this run.  Returns (windows: lists of indices into ``hours`` in time
    order; left: {index: the reason the hour is in no window})."""
    order = sorted(range(len(hours)), key=lambda i: hours[i]['t_first'])
    runs = []
    for i in order:
        gap = hours[i]['t_first'] - hours[runs[-1][-1]]['t_last'] if runs else None
        if runs and 0 < gap <= WINDOW_MAX_GAP_S:
            runs[-1].append(i)
        else:
            runs.append([i])
    windows, left = [], {}
    for run in runs:
        n = len(run) // WINDOW_HOURS
        windows.extend(run[k * WINDOW_HOURS:(k + 1) * WINDOW_HOURS] for k in range(n))
        rest = run[n * WINDOW_HOURS:]
        for i in rest:
            span = hours[run[0]]['lst'] if len(run) == 1 else f'{hours[run[0]]["lst"]}-{hours[run[-1]]["lst"]}'
            left[i] = (f'in no {WINDOW_HOURS}-hour window: the run of contiguous hours fitted by this run that holds it (LST {span}, '
                       f'{len(run)} hour{"s" if len(run) != 1 else ""}) gives {n} window{"s" if n != 1 else ""} from its start '
                       f'and leaves {len(rest)} hour{"s" if len(rest) != 1 else ""}')
    return windows, left


def _window_turn(M, weight, n_power=POWER_ITERATIONS):
    """M (C, A, H) complex: per channel and antenna the hour-mean phasors of the window's H hours (reduce_gains'
    hour_mean_phasor).  Each hour's phasors carry that hour's own reference (reduce_gains: R is the array mean of the hour),
    which differs from hour to hour by an unknown phase per channel.  (1) The hours are put on one reference the way
    reduce_gains does it for snapshots: each hour is turned by R_h = sum_a conj(z_a) M_a,h, the array mean of the hour after
    each antenna is turned by its own window phase z (the principal eigenvector of the antenna x antenna coherence over the
    hours; power iterations from the hour with the largest summed modulus).  (2) Each antenna is then turned by its own
    window mean in each channel (the mean over the hours, weight (H,) = the hours' snapshot counts): the constant phase of
    the antenna in that channel - the bandpass - cancels exactly when every hour carries the same one.  Returns the turned
    hour means (C, A, H); the common phase per channel and hour that remains cancels in every antenna pair."""
    C, A, H = M.shape
    h0 = np.argmax(np.abs(M).sum(axis=1), axis=1)
    z = M[np.arange(C), :, h0]
    R = np.zeros((C, H), complex)
    for _ in range(n_power + 1):
        nz = np.sqrt((np.abs(z) ** 2).sum(axis=1, keepdims=True))
        z = np.divide(z, nz, out=np.zeros_like(z), where=nz > 0)
        R = np.einsum('ca,cah->ch', z.conj(), M)
        z = np.einsum('cah,ch->ca', M, R.conj())
    aR = np.abs(R)
    M = M * np.divide(R.conj(), aR, out=np.zeros_like(R), where=aR > 0)[:, None, :]
    mw = (M * np.asarray(weight, float)[None, None, :]).sum(axis=2)
    am = np.abs(mw)
    return M * np.divide(mw.conj(), am, out=np.zeros_like(mw), where=am > 0)[:, :, None]


def _mean_phasor_direction(x, v, freqs):
    """(C, A), rad: the direction of the mean over an hour's snapshots of exp(-i K x / nu), per channel (freqs, Hz) and
    antenna.  x (A, T): the antenna's fitted dT about its hour mean (milli-TECU); v (A, T): the snapshots that enter.  The
    mean of an hour's phasors points at the hour's mean phase only while the phase moves by much less than a radian within
    the hour; this is the difference, known from the hour's own fitted series (zero where no snapshot enters)."""
    k = K_RAD_HZ_PER_TECU * TEC_SCALE
    out = np.zeros((len(freqs), x.shape[0]))
    for c, nu in enumerate(freqs):
        out[c] = np.angle((np.exp(-1j * k * x / nu) * v).sum(axis=1))
    return out


def _window_subband(band, nu, psi, valid, n_solved, r):
    """One subband of one source over the window, for the window's own dispersive admission: the structure function of the
    subband's phases over all the window's snapshots with each antenna's WINDOW mean subtracted (pair_D), binned and fitted
    as an hour's subband is (analyze_source); 'excess_rad2' is D(1 km) minus the fitted floor.  psi, valid (A, T): the
    phases about the window mean and where they are valid; n_solved: the snapshots the source was solved in."""
    use = valid.sum(axis=1) >= MIN_ANTENNA_FRACTION * max(int(n_solved), 1)
    D, N = pair_D(psi, valid & use[:, None])
    bins = binned(D, N, r, use)
    fit = fit_power_law([x['r_med'] for x in bins], [x['D'] for x in bins])
    d1, d1e = interp_at(bins)
    return {'band': band, 'freq_mean_hz': nu, 'antennas_used': int(use.sum()), 'D1km_rad2': d1, 'D1km_err_rad2': d1e,
            'D1km_scaled_60MHz_rad2': d1 * (nu / REFERENCE_FREQ_HZ) ** 2, 'floor_rad2': fit.get('noise_floor', float('nan')),
            'fit_ok': bool(fit.get('ok')), 'fit_reason': fit.get('reason', ''), 'beta': fit.get('beta', float('nan')),
            'excess_rad2': (d1 - fit['noise_floor']) if fit.get('ok') and np.isfinite(d1) else float('nan'),
            'curve': _curve(bins, fit if fit.get('ok') else None)}


def _window_series(name, hours, bands, enu, turns):
    """Steps (1)-(3) of WINDOW_METHOD for one source over the hours given: the whole window, or the window without one
    hour - a delete-one sample of the window's jackknife, made by the same function from the remaining hours
    (JACKKNIFE_RULE).  The antennas common to these hours, the subbands that hold the source in every one of them, the
    hour means put on one reference and turned by each antenna's mean over THESE hours, the fit of each hour mean of dT,
    and the series (each hour's fitted dT about its own hour mean plus that fitted hour mean) with its antennas in use
    and its mean squared slant factor.  turns: a cache of _mean_phasor_direction per (LST hour, subband), which is each
    hour's own whatever the other hours are.  Returns a dict: 'tf' (and x1, xn, aw, dTm, inflation) once the hour means
    are fitted, 'x' (and x0, vT, block, el, els, vs, used_t, use, m2) once there is a series; 'reason' says why a part is
    absent."""
    H = len(hours)
    A = enu.shape[0]
    src = [h['sources'].get(name) or {} for h in hours]
    use = np.ones(A, bool)
    for x in src:
        use &= x['use']
    nsnap = [len(h['grid']) for h in hours]
    # each hour's fitted dT about its own hour mean (what the hour's structure function is made of)
    dev, okv = [], []
    for x in src:
        d = x['dT']
        v = np.isfinite(d)
        n = v.sum(axis=1)
        mu = np.divide(np.where(v, d, 0.0).sum(axis=1), n, out=np.zeros(A), where=n > 0)
        dev.append(np.where(v, d - mu[:, None], 0.0))
        okv.append(v)
    # (1) each antenna's hour means against its window mean, per subband
    W, x1, xn, x3, used, skipped, turned = [], [], [], [], [], {}, {}
    for b in bands:
        subs = [h['subbands'][b] for h in hours]
        if any(name not in sb['names'] or b not in x['solved'] for sb, x in zip(subs, src)):
            skipped[b] = 'the source is not in this subband in every hour'
            continue
        M = np.stack([sb['hour_mean'][sb['names'].index(name)] for sb in subs], axis=2).astype(complex)       # (C, A, H)
        M[:, ~use, :] = 0
        # the mean of an hour's phasors is turned back to the direction of the hour's mean dT (_mean_phasor_direction)
        t2 = []
        for k, x in enumerate(src):
            key = (hours[k]['lst'], b)
            if key not in turns:
                turns[key] = _mean_phasor_direction(dev[k], okv[k] & x['solved'][b][None, :], subs[k]['frequencies_hz'])
            turn = turns[key]
            M[:, :, k] *= np.exp(-1j * turn)
            t2.append(np.mean(turn[:, use] ** 2))
        turned[b] = float(np.sqrt(np.mean(t2)))
        P = _window_turn(M, nsnap)
        wc = np.abs(P).sum(axis=(1, 2))
        if not wc.sum() > 0:
            skipped[b] = 'no valid hour mean'
            continue
        fm, i1, i3 = frequency_terms(subs[0]['frequencies_hz'], wc)
        nch = (np.abs(P) > 0).sum(axis=0)                                      # valid channels per antenna and hour
        W.append(np.divide(P.sum(axis=0), nch, out=np.zeros(P.shape[1:], complex), where=nch > 0))
        x1.append(float(i1))
        xn.append(float(fm))
        x3.append(float(i3))
        used.append(b)
    out = {'used': used, 'skipped': skipped, 'turned': turned}
    if len(used) < WINDOW_MIN_SUBBANDS:
        out['reason'] = (f'{len(used)} subbands hold the source in every hour: fewer than the {WINDOW_MIN_SUBBANDS} '
                         'that the fit of the hour means needs')
        return out
    W = np.array(W)                                                            # (B, A, H)
    aw = np.abs(W)
    aw = aw * ((aw > 0).sum(axis=0) >= WINDOW_MIN_SUBBANDS)[None]              # an antenna-hour needs that many subbands
    X = np.stack([np.asarray(x1) * K_RAD_HZ_PER_TECU * TEC_SCALE, 2 * np.pi * np.asarray(xn) * DELAY_SCALE_NS, np.ones(len(used))], axis=1)
    inflation = float(np.sqrt(np.linalg.inv(X.T @ X)[0, 0] * np.sum(X[:, 0] ** 2)))
    # (2) the same joint fit as within an hour, with the hours in the place of snapshots: the hour mean of dT per antenna
    # and hour, the instrumental delay and constant once per hour
    tf = tec_fit(np.where(aw > 0, np.angle(W), np.nan), aw, x1, xn, x3, np.arange(H), False)
    dTm = tf['dT']                                                             # (A, H) milli-TECU, against the window mean
    out.update(tf=tf, x1=x1, xn=xn, aw=aw, dTm=dTm, inflation=inflation)
    use = use & np.all(np.isfinite(dTm), axis=1)
    # (3) the window series: each hour's fitted dT, its own hour mean taken off, the fitted hour mean put in its place
    xs, x0, vs, bl, els = [], [], [], [], []
    for k, x in enumerate(src):
        ok = okv[k] & use[:, None]
        x0.append(np.where(ok, dev[k], 0.0))
        xs.append(np.where(ok, dev[k] + np.nan_to_num(dTm[:, k])[:, None], 0.0))
        vs.append(ok)
        bl.append(np.full(dev[k].shape[1], k))
        els.append(np.asarray(x['elevation'], float))
    x, x0, vT = np.concatenate(xs, axis=1), np.concatenate(x0, axis=1), np.concatenate(vs, axis=1)
    block, el = np.concatenate(bl), np.concatenate(els)
    used_t = vT.any(axis=0)
    use = use & (vT.sum(axis=1) >= MIN_ANTENNA_FRACTION * max(int(used_t.sum()), 1))
    if not used_t.any() or not use.any():
        out['reason'] = 'no antenna with a fitted dT in every hour'
        return out
    out.update(x=x, x0=x0, vT=vT, block=block, el=el, els=els, vs=vs, used_t=used_t, use=use,
               m2=float(np.nanmean(slant_factor_sq(el[used_t]))))
    return out


def _window_source(name, hours, bands, enu, r):
    """One source over the window's hours (analyze_window).  Returns its record: the window's OWN admission (the hourly
    fit's two tests on the window's data as a whole: the solved fraction over all the window's snapshots, and the
    dispersive check on each subband's structure function about the WINDOW mean) and the same values as an hour's joint fit
    (_joint_values, without the widened errors; the jackknife is over the hours, keys ..._err_jackknife_raw...), from the
    window series (_window_series).  Each delete-one-hour value of the jackknife is the same function of the five
    remaining hours: _window_series on them, its curve fitted and taken to the vertical with ITS mean squared slant
    factor (JACKKNIFE_RULE).  The hours in which the hourly fit admitted the source are listed, and do not decide."""
    A = enu.shape[0]
    rec = {'source': name, 'admitted': False, 'reasons': []}
    src = [h['sources'].get(name) or {} for h in hours]
    rec['hours_admitted_by_the_hourly_fit'] = [h['lst'] for h, x in zip(hours, src) if x.get('admitted')]
    rec['hourly_fit'] = {h['lst']: ('admitted' if x.get('admitted') else 'not a peeled source of the hour' if not x
                                    else 'not admitted: ' + '; '.join(x.get('reasons') or ['no reason recorded']))
                         for h, x in zip(hours, src)}
    # (a) the window's solved fraction: per subband over all the window's snapshots (an hour without the source counts as
    # unsolved)
    sf = {}
    for b in bands:
        n_sol = sum(int(np.sum(x['solved'][b])) for x in src if b in x.get('solved', {}))
        sf[b] = n_sol / max(sum(int(h['subbands'][b]['n_snapshots']) for h in hours), 1)
    rec['solved_fraction_by_subband'] = sf
    rec['solved_fraction_min'] = float(min(sf.values())) if sf else 0.0
    low = [b for b in bands if sf[b] < MIN_SOLVED_FRACTION]
    if low:
        rec['reasons'].append(f"solved in fewer than {MIN_SOLVED_FRACTION:.0%} of the window's snapshots in {', '.join(low)}")
    none = [h['lst'] for h, x in zip(hours, src) if 'dT' not in x]
    if none:
        rec['reasons'].append(f'no fitted dT series of the source in LST {", ".join(none)} (the hourly joint fit did not '
                              'run there)')
        return rec
    turns = {}
    ws = _window_series(name, hours, bands, enu, turns)
    used, skipped, turned = ws['used'], ws['skipped'], ws['turned']
    rec.update(subbands_of_the_hour_means=used, subbands_left_out=skipped)
    if 'tf' not in ws:
        rec['reasons'].append(ws['reason'])
        return rec
    tf, x1, xn, aw, dTm, inflation = ws['tf'], ws['x1'], ws['xn'], ws['aw'], ws['dTm'], ws['inflation']
    # (b) the window's dispersive admission: each subband on its own over the whole window.  A subband's window series is
    # each hour's phases about that hour's mean (the hour's own subband phases) plus the hour's mean phase about the
    # window mean, which is the MEASURED hour-mean phase of that subband: the joint fit's model plus its residual, so the
    # fit only chooses the turn of 2 pi (an hour mean can be several radians from the window mean at the lowest
    # subbands; where nothing wraps this is the plain angle of the hour-mean phasor)
    c1 = -K_RAD_HZ_PER_TECU * TEC_SCALE * np.asarray(x1, float)
    cn = 2 * np.pi * np.asarray(xn, float) * DELAY_SCALE_NS
    off = (c1[:, None, None] * dTm[None] + cn[:, None, None] * tf['dtau_ns'][None] + tf['dc'][None]) + tf['residual']
    per = []
    for b in bands:
        if b not in used:
            per.append({'band': b, 'freq_mean_hz': float(np.mean(hours[0]['subbands'][b]['frequencies_hz'])),
                        'reason': skipped[b]})
            continue
        i = used.index(b)
        ps, pv = [], []
        for k, x in enumerate(src):
            d = np.asarray(x['dphi'][b], float)
            v = np.isfinite(d) & np.isfinite(off[i, :, k])[:, None]
            n = v.sum(axis=1)
            mu = np.divide(np.where(v, d, 0.0).sum(axis=1), n, out=np.zeros(A), where=n > 0)
            ps.append(np.where(v, d - mu[:, None] + np.nan_to_num(off[i, :, k])[:, None], 0.0))
            pv.append(v)
        per.append(_window_subband(b, xn[i], np.concatenate(ps, axis=1), np.concatenate(pv, axis=1),
                                   sum(int(x['solved'][b].sum()) for x in src), r))
    why, alpha = _dispersive(per, range(len(per)))
    rec['reasons'].extend(why)
    rec.update(alpha=alpha, subbands=per)
    if 'x' not in ws:
        rec['reasons'].append(ws['reason'])
        return rec
    x, x0, vT, block, el, els, vs = ws['x'], ws['x0'], ws['vT'], ws['block'], ws['el'], ws['els'], ws['vs']
    used_t, use, m2 = ws['used_t'], ws['use'], ws['m2']
    m2h = [float(np.nanmean(slant_factor_sq(e[v.any(axis=0)]))) if v.any() else float('nan') for e, v in zip(els, vs)]
    conv = (K_RAD_HZ_PER_TECU * TEC_SCALE / REFERENCE_FREQ_HZ) ** 2
    rec.update({
        'antennas_used': int(use.sum()), 'snapshots_used': int(used_t.sum()), 'slant_factor_sq_mean': m2,
        'slant_factor_sq_by_hour': {h['lst']: v for h, v in zip(hours, m2h)},
        'elevation_deg': {'min': float(np.nanmin(el[used_t])), 'max': float(np.nanmax(el[used_t]))},
        'hour_mean_fit': {
            'hour_mean_dT_rms_mtecu': float(np.sqrt(np.mean(dTm[use] ** 2))),
            'hour_mean_dT_error_inflation': inflation,
            'delay_rms_ns': float(np.sqrt(np.mean(tf['dtau_ns'][use] ** 2))),
            'constant_rms_rad': float(np.sqrt(np.mean(tf['dc'][use] ** 2))),
            'mean_phasor_direction_turn_rms_rad_by_subband': {b: turned[b] for b in used},
            'residual_rms_rad_by_subband': {b: float(np.sqrt(np.nanmean(tf['residual'][i][use] ** 2)))
                                            for i, b in enumerate(used)},
            'coherence_median_by_subband': {b: float(np.median(aw[i][use])) for i, b in enumerate(used)}}})

    def delete_one(k):
        """The window without its hour k (0-based): the same function on the remaining hours."""
        one = _window_series(name, [h for j, h in enumerate(hours) if j != k], bands, enu, turns)
        if 'x' not in one:
            return [], float('nan')
        return _source_curve_D60(np.nan_to_num(one['x']), one['vT'], one['use'], r), one['m2']

    jv = _joint_values(x, vT, use, r, block, m2, f'{WINDOW_HOURS}-hour window, {name}', delete_one, widen=False)
    # beside it: the same snapshots with only the hour means taken off (what the six hourly values measure together)
    Dp, Np = _pair_D_nocenter(x0, vT & use[:, None])
    d_hourly = interp_at(binned(Dp * conv, Np, r, use))[0]
    rec['D1km_60MHz_slant_hour_means_removed_rad2'] = d_hourly
    rec['D1km_60MHz_vertical_hour_means_removed_rad2'] = d_hourly / m2
    if 'fit' not in jv:
        rec['reasons'].extend(jv['reasons'])
        rec['curve_60MHz'] = jv['curve_60MHz']
        return rec
    for k in ('fit', 'bins', 'blocks'):
        jv.pop(k)
    rec['reasons'].extend(jv.pop('reasons'))
    rec.update(_raw_jackknife_keys(jv))
    rec['admitted'] = not rec['reasons']
    return rec


WINDOW_METHOD = (
    "The structure function over the hours of one window, with each antenna's mean taken over the whole window (Mevius et "
    'al. 2016, Sec. 2 and 4), from the reduced products.  Per source: (1) the hour-mean phasors of the reduced '
    "products (hour_mean_phasor: per channel and antenna the mean phasor of the hour against that hour's reference) are "
    "turned back by the direction that the hour's own fitted dT series gives to the mean of its phasors (the mean of an "
    "hour's phasors points at the hour's mean phase only while the phase moves by much less than a radian within the hour), "
    "put on one reference over the hours and turned by each antenna's window mean in each channel, which cancels the bandpass "
    'when every hour used the same bandpass table, then averaged over the valid channels of the subband; (2) the joint fit '
    'across subbands (the fit of the hours, with the hours in the place of snapshots and the instrumental delay and constant '
    f"once per hour) gives each antenna's hour mean of dT against its window mean, where the antenna has at least "
    f'{WINDOW_MIN_SUBBANDS} valid subbands in that hour (three values are fitted per antenna and hour; '
    'hour_mean_dT_error_inflation is the error of that dT over its error with dT fitted alone); (3) the window series is '
    "each hour's fitted dT with its own hour mean taken off and that "
    'fitted hour mean put in its place; (4) its structure function is binned, fitted and gated as an hour is, with a '
    'delete-one-HOUR jackknife (raw: six samples and no calibration, so no widening factor; keys and columns '
    '..._err_jackknife_raw...).  Each delete-one value is the same function of the five remaining hours: steps (1)-(3) on '
    "them (their common antennas and subbands, the hour means about the five hours' mean, the fit of the hour means, the "
    'series), then the binning, the fit and ITS mean squared slant factor (jackknife_delete_one lists the six values).  The '
    'vertical values divide by the mean squared slant factor of the window (it changes over '
    "six hours: slant_factor_sq_by_hour).  ADMISSION is the window's own (implementing ruling 4 of "
    'R-GREGG-20261208-DIFFRACTIVE-DEFAULTS-NU3-OFF-HOURLY-TERMS-WIDENED-JK-6H; refactor chat 2026-12-08): the two tests of '
    "the hourly fit applied to the window's data as a whole - the source is solved in at least "
    f"{MIN_SOLVED_FRACTION:.0%} of the window's snapshots in every subband, and it is dispersive: in every subband on its "
    "own, D(1 km) of the subband's phases about the WINDOW mean (each hour's phases about its hour mean plus the measured "
    "hour-mean phase of that subband about the window mean) minus that subband's fitted floor is positive, and these values "
    f'fall as nu^alpha with |alpha - ({ALPHA_EXPECTED:+.0f})| <= {ALPHA_TOLERANCE}.  The hours in which the hourly fit '
    "admitted the source are listed and do not decide (hours_admitted_by_the_hourly_fit).  The source needs the hourly joint "
    "fit's dT series in every hour.  The combined value is the geometric mean over the sources the window admits.")


def analyze_window(hours):
    """One window from its hours' window inputs (analyze_hour's ``window_input``), in time order.  The value is 'not
    available', with the reason and never a value, when: a reduced product holds no hour means (reduced schema 1); the
    bandpass table (or the XY table) of a subband is not one and the same over the window's hours, or is not named; the
    antennas differ between the hours; no source passes the window's own admission (_window_source: the solved fraction
    and the dispersive check on the window's data as a whole; a source also needs the hourly joint fit's dT series in
    every hour and WINDOW_MIN_SUBBANDS subbands that hold it in every hour); or the window's fit does not pass the
    measurement gate.  The hourly fit's admission of a source does not decide; the hours in which it held are listed."""
    lsts = [h['lst'] for h in hours]
    out = {'window': f'LST {lsts[0]}-{lsts[-1]}', 'date': hours[0]['date'], 'lst_hours': lsts, 'utc_start': hours[0]['utc_start'],
           'utc_end': hours[-1]['utc_end'], 'snapshots_by_hour': {h['lst']: int(len(h['grid'])) for h in hours},
           'n_snapshots': int(sum(len(h['grid']) for h in hours)),
           'gaps_between_hours_s': [float(b['grid'][0] - a['grid'][-1]) for a, b in zip(hours[:-1], hours[1:])],
           'hour_status': {h['lst']: h['status'] for h in hours},          # the headline's; the window uses the fit below
           'hour_status_all_subbands': {h['lst']: h['status_all_subbands'] for h in hours}, 'status': 'not available', 'reasons': []}
    why = out['reasons']
    bands_all = []
    for h in hours:
        bands_all += [b for b in h['subbands'] if b not in bands_all]
    bands_all.sort(key=lambda b: float(np.mean(next(h['subbands'][b]['frequencies_hz'] for h in hours if b in h['subbands']))))
    no_means = [h['lst'] for h in hours if any(x['hour_mean'] is None for x in h['subbands'].values())]
    if no_means:
        why.append(f'{NO_HOUR_MEANS} (LST {", ".join(no_means)}: reduced schema 1; reduce the hour again)')
    # the calibration tables: one and the same per subband over the window
    out['bandpass_tables'] = sorted({str(h['subbands'][b]['bandpass_table']) for h in hours for b in h['subbands']})
    for key, label in (('bandpass_table', 'bandpass table'), ('xy_table', 'XY-phase table')):
        mixed, unnamed = [], []
        for b in bands_all:
            t = [h['subbands'][b][key] for h in hours if b in h['subbands']]
            if key == 'bandpass_table' and any(x is None for x in t):
                unnamed.append(b)
            elif len(set(t)) > 1:
                mixed.append(b)
        if unnamed:
            why.append(f'no {label} is named in the reduced product of subband {", ".join(unnamed)}: that every hour used the '
                       'same one cannot be shown')
        if mixed:
            b = mixed[0]
            per = '; '.join(f'LST {h["lst"]}: {h["subbands"][b][key]}' for h in hours if b in h['subbands'])
            why.append(f'the {label} changes inside the window in subband {", ".join(mixed)} ({b}: {per}): the window mean '
                       'does not cancel it')
    enu, ai = hours[0]['enu'], hours[0]['antenna_indices']
    if any(not np.array_equal(h['antenna_indices'], ai) or h['enu'].shape != enu.shape
           or np.max(np.abs(h['enu'] - enu)) > 1e-3 for h in hours[1:]):
        why.append('the antenna indices or positions differ between the hours')
    names = []
    for h in hours:
        names += [n for n in h['sources'] if n not in names]
    # the hourly fit's admission of each source, hour by hour: listed, it does not decide the window's admission
    out['hours_admitted_by_the_hourly_fit'] = {n: [h['lst'] for h in hours if h['sources'].get(n, {}).get('admitted')]
                                               for n in names}
    if not names:
        why.append("no peeled source in the window's hours")
    if why:
        return out
    common = [b for b in bands_all if all(b in h['subbands'] for h in hours)]
    left = {b: 'not in every hour' for b in bands_all if b not in common}
    for b in list(common):
        f0 = hours[0]['subbands'][b]['frequencies_hz']
        if any(not np.array_equal(h['subbands'][b]['frequencies_hz'], f0) for h in hours[1:]):
            common.remove(b)
            left[b] = 'its channel frequencies differ between the hours'
    out.update(subbands=common, subbands_left_out=left)
    r, _ = pair_geometry(enu)
    srcs = [_window_source(n, hours, common, enu, r) for n in names]
    comb = _raw_jackknife_keys(combine_sources(srcs, f'combined {WINDOW_HOURS}-hour window', secondary=True, widen=False))
    hr = [x.get('D1km_60MHz_vertical_hour_means_removed_rad2') for x in srcs if x.get('admitted')]
    if hr and all(_finite(v) and v > 0 for v in hr):
        comb['D1km_60MHz_vertical_hour_means_removed_rad2'] = math.exp(np.mean(np.log(hr)))
    out.update(sources=srcs, combined=comb, jackknife='delete-one-hour, raw: no widening factor (six samples, no calibration); '
                                                      'each delete-one value is the window method on the five remaining '
                                                      'hours, with their mean squared slant factor (jackknife_delete_one)')
    if comb['n_sources'] and not comb['reasons']:
        out['status'] = 'measured'
    elif comb['n_sources']:                        # admitted sources, but the combined fit failed the gate
        why.extend(comb['reasons'])
    else:
        why.append("no source passes the window's own admission ("
                   + '; '.join(f'{x["source"]}: ' + '; '.join(x['reasons'] or ['not admitted']) for x in srcs) + ')')
    return out


def _suffixed(k, suffix):
    """The column name of a value of another fit: the suffix goes before the unit."""
    for unit in ('_rad2', '_m'):
        if k.endswith(unit):
            return k[:-len(unit)] + suffix + unit
    return k + suffix


WINDOW_SUFFIX = f'_window{WINDOW_HOURS}h'
# the window's jackknife is over its hours and is not widened: ..._err_jackknife_raw... (_raw_jackknife_keys)
WINDOW_NIGHT_KEYS = ['D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2',
                     'D1km_60MHz_vertical_err_jackknife_raw_rad2',
                     'D1km_60MHz_vertical_minus_floor_rad2', 'D1km_60MHz_vertical_hour_means_removed_rad2',
                     *_keys('{}_m', '{}_err_formal_m', '{}_err_jackknife_raw_m'), 'beta', 'beta_err_formal', 'beta_err_jackknife_raw',
                     'noise_floor_60MHz_vertical_rad2', 'noise_floor_fraction_of_D1km', 'fit_r_min_m', 'fit_r_max_m']
# window6h_sources: the sources the window's own admission passed; window6h_sources_hourly_admission: per such source, the
# hours of the window in which the hourly fit admitted it
WINDOW_COLUMNS = ([f'window{WINDOW_HOURS}h', f'window{WINDOW_HOURS}h_status', f'window{WINDOW_HOURS}h_sources',
                   f'window{WINDOW_HOURS}h_sources_hourly_admission']
                  + [_suffixed(k, WINDOW_SUFFIX) for k in WINDOW_NIGHT_KEYS])
NOT_FITTED_BY_THIS_RUN = ('not available: the hour was not fitted by this run (a window is built from the hours fitted in one '
                          "'run' or 'refit')")


def night_windows(date, hours, refused=(), log=print):
    """The 6-hour windows of one night from the hours this run fitted (their window inputs, analyze_hour) and the hours it
    refused ([{lst, reason}]).  Returns (the night's window record, {lst: the hour's window columns of the night table})."""
    plan = [{'lst': h['lst'], 't_first': float(h['grid'][0]), 't_last': float(h['grid'][-1])} for h in hours]
    windows, left = plan_windows(plan)
    order = sorted(range(len(hours)), key=lambda i: plan[i]['t_first'])
    recs, cols, hour_rows = [], {}, {}
    for w in windows:
        wr = analyze_window([hours[i] for i in w])
        wr['number'] = len(recs) + 1
        recs.append(wr)
        measured = wr['status'] == 'measured'
        c = {f'window{WINDOW_HOURS}h': wr['window'],
             f'window{WINDOW_HOURS}h_status': 'measured' if measured else 'not available: ' + '; '.join(wr['reasons'])}
        if measured:                                   # a window that is not available has reasons, never a value
            c[f'window{WINDOW_HOURS}h_sources'] = wr['combined']['sources']
            adm = wr['hours_admitted_by_the_hourly_fit']
            c[f'window{WINDOW_HOURS}h_sources_hourly_admission'] = [
                f'{n}: {" ".join(adm[n]) or "no hour"} ({len(adm[n])} of {len(w)} hours)' for n in wr['combined']['sources']]
            c.update({_suffixed(k, WINDOW_SUFFIX): wr['combined'].get(k) for k in WINDOW_NIGHT_KEYS})
        for i in w:
            cols[hours[i]['lst']] = c
            hour_rows[i] = {'window': wr['window'], 'window_status': c[f'window{WINDOW_HOURS}h_status']}
        log(f'window {wr["window"]} {date}: {c[f"window{WINDOW_HOURS}h_status"]}')
    for i, why in left.items():
        no_means = any(x['hour_mean'] is None for x in hours[i]['subbands'].values())
        status = 'not available: ' + (NO_HOUR_MEANS if no_means else why)
        cols[hours[i]['lst']] = {f'window{WINDOW_HOURS}h_status': status}
        hour_rows[i] = {'window': None, 'window_status': status}
    for e in refused:
        cols[e['lst']] = {f'window{WINDOW_HOURS}h_status': 'not available: the hour was refused by this run'}
    rec = {'record': f'ionospheric diffractive scale, the {WINDOW_HOURS}-hour windows of one night', 'schema': RECORD_SCHEMA,
           'created_utc': _utcnow(), 'code': _code_version(fit=True), 'settings': _settings(fit=True), 'date': date,
           'window_hours': WINDOW_HOURS, 'method': WINDOW_METHOD, 'window_rule': WINDOW_RULE,
           'hours': [dict(lst=hours[i]['lst'], utc_start=hours[i]['utc_start'], utc_end=hours[i]['utc_end'],
                          n_snapshots=int(len(hours[i]['grid'])), status=hours[i]['status'],
                          status_all_subbands=hours[i]['status_all_subbands'],
                          reduced_files=[x['reduced_file'] for x in hours[i]['subbands'].values()],
                          reduced_sha256={b: x['reduced_sha256'] for b, x in hours[i]['subbands'].items()},
                          **hour_rows[i]) for i in order],
           'hours_refused_by_this_run': list(refused), 'n_windows': len(recs),
           'n_windows_measured': sum(w['status'] == 'measured' for w in recs), 'windows': recs}
    return rec, cols


def _supersede(out_dir, name, date, ext, log):
    """A night product's name carries its number of hours: one of the same night with another count is superseded and is
    removed after the new one is placed (this tool's own summaries, rebuilt from the records)."""
    d = date.replace('-', '')
    stem = name.split('_allsky_')[0] + '_allsky_' + d + '-' + d + '_N'
    for old in glob.glob(os.path.join(out_dir, stem + '*' + ext)):
        if os.path.basename(old) != name:
            os.remove(old)
            log(f'{os.path.basename(old)} superseded by {name}: removed')


def write_windows(out_dir, wrec, log=print):
    """The night's window record (JSON), named by product_name ('windows': the night's allsky form with the number of hours
    this run handled)."""
    from exopipe.phase3.core import placement
    n = len(wrec['hours']) + len(wrec['hours_refused_by_this_run'])
    name = product_name('windows', None, date=wrec['date'], n_hours=n, ext='.json')
    dst = os.path.join(out_dir, name)
    text = json.dumps(_clean(wrec), indent=1, default=_json_default, allow_nan=False) + '\n'
    os.makedirs(out_dir, exist_ok=True)
    with placement.atomic(dst, tag='diffscale') as tmp:
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(text)
    _supersede(out_dir, name, wrec['date'], '.json', log)
    log(f'windows {dst} ({wrec["n_windows"]} windows, {wrec["n_windows_measured"]} measured)')
    return dst


# ---- writing an hour -------------------------------------------------------------------------------------------------------------
SOURCE_COLUMNS = ['date', 'lst', 'source', 'admitted', 'reasons', 'elevation_min_deg', 'elevation_max_deg', 'slant_factor_sq_mean',
                  'solved_fraction_min', 'converged_fraction_min', 'antennas_used', 'snapshots_used', 'alpha',
                  'D1km_60MHz_slant_rad2', 'D1km_60MHz_slant_err_formal_rad2', 'D1km_60MHz_slant_err_jackknife_rad2',
                  'D1km_60MHz_slant_err_widened_jackknife_rad2', 'jackknife_blocks',
                  'D1km_60MHz_vertical_rad2', 'D1km_60MHz_slant_minus_floor_rad2', 'D1km_60MHz_vertical_minus_floor_rad2',
                  # the vertical D(1 km) has its OWN errors (review 2026-12-09): each delete-one value is divided by the
                  # slant factor of its remaining snapshots (JACKKNIFE_RULE), so they do not follow from the slant ones
                  'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
                  'D1km_60MHz_vertical_err_widened_jackknife_rad2',
                  'beta', 'beta_err_formal', 'beta_err_jackknife', 'beta_err_widened_jackknife', 'r_diff_60MHz_slant_m',
                  'r_diff_60MHz_vertical_m', 'r_diff_60MHz_vertical_err_formal_m', 'r_diff_60MHz_vertical_err_jackknife_m',
                  'r_diff_60MHz_vertical_err_widened_jackknife_m',
                  *_keys('{}_vertical_m', '{}_vertical_err_formal_m', scales=QUOTED_SCALES), 'r_diff_60MHz_fixed_beta_vertical_m',
                  'noise_floor_60MHz_rad2', 'noise_floor_fraction_of_D1km', 'fit_r_min_m', 'fit_r_max_m', 'fit_n_bins', 'q',
                  'psi_deg', 'field_angle_deg', 'nondispersive_D1km_60MHz_rad2', 'D1km_60MHz_slant_blockmean_subtracted_rad2',
                  *_keys('{}_vertical_err_jackknife_m', '{}_vertical_err_widened_jackknife_m', scales=QUOTED_SCALES),
                  'third_order_term']


def _a40(k):
    """The column name of a second-fit (subbands above 40 MHz) value."""
    return _suffixed(k, '_above40MHz')


A40_SOURCE_KEYS = ['admitted', 'reasons', 'alpha', 'D1km_60MHz_slant_rad2', 'D1km_60MHz_slant_err_formal_rad2',
                   'D1km_60MHz_slant_err_jackknife_rad2', 'D1km_60MHz_slant_err_widened_jackknife_rad2',
                   'D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2',
                   'D1km_60MHz_vertical_err_jackknife_rad2', 'D1km_60MHz_vertical_err_widened_jackknife_rad2', 'beta',
                   'beta_err_formal', 'beta_err_jackknife', 'beta_err_widened_jackknife',
                   *_keys('{}_vertical_m', '{}_vertical_err_jackknife_m', '{}_vertical_err_widened_jackknife_m'),
                   'noise_floor_60MHz_rad2', 'noise_floor_fraction_of_D1km']
A40_NIGHT_KEYS = ['D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
                  'D1km_60MHz_vertical_err_widened_jackknife_rad2',
                  'beta', 'beta_err_formal', 'beta_err_jackknife', 'beta_err_widened_jackknife',
                  *_keys('{}_m', '{}_err_jackknife_m', '{}_err_widened_jackknife_m'), 'noise_floor_60MHz_vertical_rad2',
                  'noise_floor_fraction_of_D1km']
SOURCE_COLUMNS += [_a40(k) for k in A40_SOURCE_KEYS]


def _cens(k):
    """The column name of a value of the refit without the highest subbands (_censored_fit)."""
    return _suffixed(k, '_censored')


CENSORED_SOURCE_KEYS = ['case', 'subbands', 'subbands_left_out', 'subbands_below_floor', 'subbands_not_measured',
                        'subbands_not_solved'] + A40_SOURCE_KEYS
LOW_BAND_KEYS = ['ratio', 'n_low_subbands', 'n_reference_subbands']
LIMIT_SOURCE_KEYS = [k for k in LIMIT_VALUES if k != 'elevation_mean_deg'] + ['reasons']                   # (it has its column)
SOURCE_COLUMNS += ['headline_source'] + [_cens(k) for k in CENSORED_SOURCE_KEYS] + [
    'low_band_excess_' + k for k in LOW_BAND_KEYS] + ['elevation_mean_deg', 'jupiter_elevation_deg'] + [
    'limit_' + k for k in LIMIT_SOURCE_KEYS]
SOURCE_EXTRAPOLATED = _extrapolated_columns(SOURCE_COLUMNS)
SOURCE_COLUMNS += list(SOURCE_EXTRAPOLATED)


def _good(k):
    """The column name of a value of the fit without the bad subbands (_good_subbands_fit)."""
    return _suffixed(k, '_goodSubbands')


GOOD_SOURCE_KEYS = ['tried', 'subbands', 'subbands_left_out'] + A40_SOURCE_KEYS
GOOD_COLUMNS = [_good(k) for k in GOOD_SOURCE_KEYS]
SOURCE_COLUMNS += GOOD_COLUMNS + list(_extrapolated_columns(GOOD_COLUMNS))
SOURCE_EXTRAPOLATED.update(_extrapolated_columns(GOOD_COLUMNS))
# the headline's columns; its status and reasons are the columns 'status' and 'reasons'
HEADLINE_COLUMNS = ['status_text', 'headline_fit', 'headline_sources', 'headline_subbands',
                    'headline_subbands_left_out'] + ['headline_' + k for k in HEADLINE_VALUES] + [
                        'headline_data_problem_subbands']
# the lower limit, of an hour without a measured value or beside a value with a large error (limit_beside_value): columns of its own,
# empty in every other hour; the column 'status' says which it is
LIMIT_COLUMNS = ['headline_' + k for k in list(EXTRAPOLATED) + ['no_value_status', 'no_limit_reason']] + [
    'lower_limit_' + k for k in ['source'] + LIMIT_VALUES + ['r_diff_of_the_hour_confidence', 'sources_without_noise_value']]
DR_COLUMNS = ['date', 'lst', 'source', 'curve', 'freq_mean_hz', 'r_lo_m', 'r_hi_m', 'r_med_m', 'n_pairs', 'D_rad2', 'D_err_rad2',
              'D_fit_rad2', 'residual_log']
# The columns of step 1.5 in their order, then those added with the headline (2026-12-22).  'status' and 'reasons' are the
# headline's.  The value columns WITHOUT a prefix or suffix (n_sources_admitted, D1km_..., r_diff_..., beta, ...) are those of the
# fit over ALL subbands, as they always were, and status_all_subbands says whether they are measured; the headline's values are
# the headline_... columns.
NIGHT_COLUMNS = ['date', 'lst', 'status', 'utc_start', 'utc_end', 'n_subbands', 'n_sources_admitted', 'sources_admitted',
                 'D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
                 'D1km_60MHz_vertical_err_widened_jackknife_rad2', 'jackknife_blocks',
                 'D1km_60MHz_vertical_minus_floor_rad2',
                 *_keys('{}_m', '{}_err_formal_m', '{}_err_jackknife_m', '{}_err_widened_jackknife_m'),
                 'beta', 'beta_err_formal', 'beta_err_jackknife', 'beta_err_widened_jackknife'] + [
                     'jackknife_widening_factor_' + k for k in JACKKNIFE_WIDENING] + [
                 'jackknife_calibration', 'r_diff_60MHz_fixed_beta_m', 'noise_floor_60MHz_vertical_rad2',
                 'noise_floor_fraction_of_D1km', 'fit_r_min_m', 'fit_r_max_m', 'D1km_60MHz_vertical_blockmean_subtracted_rad2',
                 'third_order_term', 'instrument_terms', 'refused_subbands', 'status_above40MHz',
                 'n_sources_admitted_above40MHz', 'sources_admitted_above40MHz'] + [
                     _a40(k) for k in A40_NIGHT_KEYS] + ['reasons_above40MHz'] + WINDOW_COLUMNS + [
                 'hour_excluded_full', 'excluded_subbands', 'record', 'refusal', 'reasons'] + HEADLINE_COLUMNS + [
                 'status_all_subbands', 'reasons_all_subbands', 'low_band_excess_source'] + [
                     'low_band_excess_' + k for k in LOW_BAND_KEYS] + [
                 'low_band_excess_source_elevation_deg', 'jupiter_elevation_deg'] + LIMIT_COLUMNS
NIGHT_EXTRAPOLATED = _extrapolated_columns(NIGHT_COLUMNS)        # the fits over all subbands and above 40 MHz, and the 6-hour window
NIGHT_COLUMNS += list(NIGHT_EXTRAPOLATED) + ['headline_left_out_reasons', 'outer_antennas_missing']


def _fmt(v):
    if v is None:
        return ''
    if isinstance(v, (bool, np.bool_)):
        return 'true' if v else 'false'
    if isinstance(v, (float, np.floating)):
        return '' if not np.isfinite(v) else repr(float(v))
    if isinstance(v, (list, tuple)):
        return '; '.join(str(x) for x in v)
    return str(v)


def _csv_text(columns, rows, provenance):
    buf = io.StringIO()
    buf.write('# provenance: ' + json.dumps(provenance, default=str) + '\n')
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(columns)
    for r in rows:
        w.writerow([_fmt(r.get(c)) for c in columns])
    return buf.getvalue()


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def source_rows(rec):
    rows = []
    for s in rec['sources']:
        an = s.get('anisotropy') or {}
        row = {k: s.get(k) for k in SOURCE_COLUMNS}
        row.update(date=rec['date'], lst=rec['lst'], reasons=s['reasons'],
                   elevation_min_deg=(s.get('elevation_deg') or {}).get('min'),
                   elevation_max_deg=(s.get('elevation_deg') or {}).get('max'),
                   q=an.get('q'), psi_deg=an.get('psi_deg'))
        a40 = s.get('above_40MHz') or {}
        row.update({_a40(k): a40.get(k) for k in A40_SOURCE_KEYS})
        row.update({_cens(k): s['censored_above_40MHz'].get(k) for k in CENSORED_SOURCE_KEYS})
        row.update({_good(k): s['good_above_40MHz'].get(k) for k in GOOD_SOURCE_KEYS})
        row.update({'low_band_excess_' + k: (s.get('low_band_excess') or {}).get(k) for k in LOW_BAND_KEYS})
        row.update({'limit_' + k: s['limit_above_40MHz'].get(k) for k in LIMIT_SOURCE_KEYS})
        row.update(headline_source=s['source'] in rec['headline']['sources'],
                   elevation_mean_deg=(s.get('elevation_deg') or {}).get('mean'),
                   jupiter_elevation_deg=rec['jupiter_elevation_deg'])
        row.update({k: extrapolated(row[v]) for k, v in SOURCE_EXTRAPOLATED.items()})
        rows.append(row)
    return rows


def dr_rows(rec):
    rows = []
    for s in rec['sources']:
        for b in s.get('curve_60MHz', []):
            rows.append(dict(date=rec['date'], lst=rec['lst'], source=s['source'], curve='joint_dTEC_60MHz_slant',
                             freq_mean_hz=REFERENCE_FREQ_HZ, r_lo_m=b['r_lo'], r_hi_m=b['r_hi'], r_med_m=b['r_med'],
                             n_pairs=b['n_pairs'], D_rad2=b['D'], D_err_rad2=b['D_err'], D_fit_rad2=b.get('D_fit'),
                             residual_log=b.get('residual_log')))
        for e in s.get('subbands', []):
            for b in e.get('curve', []):
                rows.append(dict(date=rec['date'], lst=rec['lst'], source=s['source'], curve=f'subband_{e["band"]}',
                                 freq_mean_hz=e['freq_mean_hz'], r_lo_m=b['r_lo'], r_hi_m=b['r_hi'], r_med_m=b['r_med'],
                                 n_pairs=b['n_pairs'], D_rad2=b['D'], D_err_rad2=b['D_err'], D_fit_rad2=b.get('D_fit'),
                                 residual_log=b.get('residual_log')))
    for b in rec['combined'].get('curve_60MHz_vertical', []):
        rows.append(dict(date=rec['date'], lst=rec['lst'], source='combined', curve='combined_60MHz_vertical',
                         freq_mean_hz=REFERENCE_FREQ_HZ, r_lo_m=b['r_lo'], r_hi_m=b['r_hi'], r_med_m=b['r_med'],
                         n_pairs=b['n_pairs'], D_rad2=b['D'], D_err_rad2=b['D_err'], D_fit_rad2=b.get('D_fit'),
                         residual_log=b.get('residual_log')))
    return rows


def night_row(rec, record_name):
    c = rec.get('combined', {})
    ex = rec.get('exclusion', {})
    measured = rec['status_all_subbands'] == 'measured'          # the fit over all subbands: the columns without a suffix
    c40 = rec.get('combined_above_40MHz') or {}
    m40 = c40.get('status') == 'measured'
    row = dict(date=rec['date'], lst=rec['lst'], status=rec['status'], utc_start=rec['utc_start'], utc_end=rec['utc_end'],
               n_subbands=len(rec['subbands']), n_sources_admitted=c.get('n_sources', 0), sources_admitted=c.get('sources', []),
               hour_excluded_full=ex.get('hour_excluded_full') if ex.get('checked') else None,
               excluded_subbands=ex.get('excluded_subbands') if ex.get('checked') else None, record=record_name,
               reasons=json.dumps(rec['no_measurement_reasons']) if rec.get('no_measurement_reasons') else '',
               status_text=rec['status_text'], status_all_subbands=rec['status_all_subbands'],
               reasons_all_subbands='' if measured else json.dumps(rec.get('no_measurement_reasons_all_subbands', {})),
               third_order_term=rec.get('third_order_term'), instrument_terms=rec.get('instrument_terms'),
               refused_subbands=json.dumps(rec.get('refused_subbands') or []), status_above40MHz=c40.get('status'),
               # the second fit has its own admission: its sources can differ from the primary fit's, and its combined
               # value is then not the same directions' (LST 05h 2024-12-19: Tau A against Tau A and Cas A, a factor 6)
               n_sources_admitted_above40MHz=c40.get('n_sources', 0), sources_admitted_above40MHz=c40.get('sources', []),
               reasons_above40MHz='' if m40 else json.dumps(c40.get('no_measurement_reasons', {})))
    jw = rec.get('jackknife_widening') or {}
    cal = jw.get('calibration') or {}
    row.update({'jackknife_widening_factor_' + k: v for k, v in (jw.get('factors') or {}).items()})
    row.update(jackknife_calibration=f'{cal.get("id")}; {cal.get("file")}; sha256 {cal.get("sha256")}' if cal else None)
    if measured:                                   # a fit without a measurement has reasons, never a value
        row.update({k: c.get(k) for k in NIGHT_COLUMNS if k in c and k != 'reasons'})
    if m40:
        row.update({_a40(k): c40.get(k) for k in A40_NIGHT_KEYS})
    h, x = rec['headline'], rec['low_band_excess']
    row.update({'headline_' + k: h[k] for k in ['fit', 'sources'] + HEADLINE_VALUES})
    row.update({'headline_' + k: json.dumps(h[k]) if h[k] else '' for k in ('subbands', 'subbands_left_out', 'left_out_reasons',
                                                                             'data_problem_subbands')})
    row.update(outer_antennas_missing=list(rec['outer_antennas_missing']))
    row.update({'low_band_excess_' + k: x.get(k) for k in ['source', 'source_elevation_deg'] + LOW_BAND_KEYS})
    row.update({'headline_' + k: h[k] for k in list(EXTRAPOLATED) + ['no_value_status', 'no_limit_reason']})
    row.update({'lower_limit_' + k: v for k, v in (h['lower_limit'] or h['limit_beside_value'] or {}).items()})
    row.update(jupiter_elevation_deg=rec['jupiter_elevation_deg'])
    return row


def _provenance_short(rec):
    return {'product': 'diffractive scale', 'record_schema': rec['schema'], 'code': rec['code'], 'created_utc': rec['created_utc'],
            'date': rec['date'],
            'lst': rec['lst'], 'inputs': [{'band': s['band'], 'input_file': s['input_file'], 'input_sha256': s['input_sha256'],
                                           'reduced_sha256': s['reduced_sha256'], 'bandpass_table': s['bandpass_table']}
                                          for s in rec['subbands']],
            'peel_settings': rec['peel_settings'], 'antenna_positions': rec['antenna_positions'], 'settings': rec['settings'],
            'exclusion': rec['exclusion'], 'scale_definition': SCALE_DEFINITION}


def write_hour(rec, out_dir, plot=True, extra=None):
    """The hour's products (record JSON, per-source CSV, D(r) CSV, plot PNG), placed together (placement.atomic_many) with
    ``extra`` ({path: bytes}, the reduced band-hours of a ``run``)."""
    extra = extra or {}
    from exopipe.phase3.core import placement
    epoch = rec['utc_start'].replace('-', '').replace(':', '')[:15]
    names = {k: product_name(k, 'Full', lst=rec['lst'], epoch=epoch, ext=e)
             for k, e in (('record', '.json'), ('sources', '.csv'), ('dr', '.csv'), ('plot', '.png'))}
    if not plot:
        names.pop('plot')
    os.makedirs(out_dir, exist_ok=True)
    dsts = {k: os.path.join(out_dir, n) for k, n in names.items()}
    rec['products'] = {k: os.path.basename(v) for k, v in dsts.items()}
    prov = _provenance_short(rec)
    texts = {'record': json.dumps(_clean(rec), indent=1, default=_json_default, allow_nan=False) + '\n',
             'sources': _csv_text(SOURCE_COLUMNS, source_rows(rec), prov),
             'dr': _csv_text(DR_COLUMNS, dr_rows(rec), prov)}
    for d in extra:
        os.makedirs(os.path.dirname(d) or '.', exist_ok=True)
    with placement.atomic_many(list(extra) + list(dsts.values())) as tmps:
        for d, raw in extra.items():
            _write_bytes_into(tmps[d], raw, d)
        for k in ('record', 'sources', 'dr'):
            with open(tmps[dsts[k]], 'w', encoding='utf-8') as f:
                f.write(texts[k])
            with open(tmps[dsts[k]], encoding='utf-8') as f:
                if f.read() != texts[k]:
                    _refuse(f'{dsts[k]}: re-read differs from what was written')
        if plot:
            plot_hour(rec, tmps[dsts['plot']])
            if os.path.getsize(tmps[dsts['plot']]) < 1000:
                _refuse(f'{dsts["plot"]}: the plot was not written')
    return dsts


# ---- the diagnostic plot ---------------------------------------------------------------------------------------------------------
_SERIES = ['#2a78d6', '#eb6834', '#1baf7a']           # categorical slots 1-3 (measured, fit, floor)
_SEQ = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281', '#0d366b']   # sequential blue (steps 250-700), low -> high frequency
_INK, _MUTED = '#0b0b0b', '#52514e'


def plot_hour(rec, path):
    """Color diagnostic, one row per source, the headline in the title and the fit over all subbands in its second line: (a) D(r)
    at 60 MHz (slant) from the joint fit above 40 MHz (without the highest subbands where these are below the noise floor)
    with the fitted power law and floor, and the points of the joint fit over all subbands in gray;
    (b) each subband's own D(r), scaled by (nu/60 MHz)^2, colored by frequency; (c) D / r^beta against position angle for
    baselines of 0.6-2.4 km with the fitted psi (the field direction is not drawn: FIELD_ANGLE_REASON)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    srcs = rec['sources']
    n = max(len(srcs), 1)
    fig, axes = plt.subplots(n, 3, figsize=(15, 3.6 * n + 0.8), squeeze=False)
    fig.patch.set_facecolor('#fcfcfb')
    def values(c, mark=''):
        return (f'combined vertical D(1 km, 60 MHz) = {c["D1km_60MHz_vertical_rad2"]:.2e} rad$^2$, '
                f'r$_{{diff}}$(60 MHz) = {c.get("r_diff_60MHz_m", float("nan")) / 1e3:.1f} km{mark}, beta = {c.get("beta", float("nan")):.2f}')
    h = rec['headline']
    title = (f'Diffractive scale, LST {rec["lst"]} {rec["date"]} ({rec["utc_start"][:16]} to {rec["utc_end"][11:16]} UTC), above '
             f'40 MHz: {rec["status_text"]}')
    title = '\n'.join(textwrap.wrap(title, 170))
    if h['fit']:
        title += '\n' + values(h, EXTRAPOLATED_TEXT if h['r_diff_60MHz_extrapolated'] else '')
    c = rec.get('combined', {})
    title += f'\nall subbands: {rec["status_all_subbands"]}' + (
        '; ' + values(c, EXTRAPOLATED_TEXT if extrapolated(c.get('r_diff_60MHz_m')) else '') if c.get('n_sources') else '')
    fig.suptitle(title, fontsize=11, color=_INK, y=1 - 0.08 / fig.get_figheight(), va='top')
    for row, s in enumerate(srcs):
        ax0, ax1, ax2 = axes[row]
        for ax in (ax0, ax1, ax2):
            ax.set_facecolor('#fcfcfb')
            ax.grid(True, which='both', color='#e4e3df', linewidth=0.6)
            ax.tick_params(colors=_MUTED, labelsize=8)
        hs = _above_40mhz_entry(s)
        left = hs.get('subbands_left_out')
        status = ('admitted' + (f' without {", ".join(left)}' if left else '')
                  + ('' if s['source'] in h['sources'] else ', not in the headline') if hs['admitted']
                  else 'not admitted above 40 MHz: ' + '; '.join(_reasons_above_40mhz(s)))
        status = textwrap.shorten(status, 230, placeholder=' ...')
        status = '\n'.join(textwrap.wrap(status, 66))         # stays within the left panel's width
        cv, cv_all = hs.get('curve_60MHz', []), s.get('curve_60MHz', [])
        if cv_all:
            ax0.plot([b['r_med'] for b in cv_all], [b['D'] for b in cv_all], 'o', ms=4, mfc='none', color=_MUTED,
                     label='measured, all subbands')
        if cv:
            r = np.array([b['r_med'] for b in cv])
            d = np.array([b['D'] for b in cv])
            e = np.array([b['D_err'] for b in cv])
            ax0.errorbar(r, d, yerr=e, fmt='o', ms=4, color=_SERIES[0], elinewidth=1,
                         label=f'measured (bin median), {len(hs["subbands"])} subbands above 40 MHz')
            if hs.get('beta') is not None and 'r_diff_60MHz_slant_m' in hs:
                rr = np.logspace(np.log10(BIN_MIN_M), np.log10(BIN_MAX_M), 100)
                ax0.plot(rr, (rr / hs['r_diff_60MHz_slant_m']) ** hs['beta'] + hs['noise_floor_60MHz_rad2'], color=_SERIES[1],
                         lw=2, label=f'fit: beta {hs["beta"]:.2f}, r_diff {hs["r_diff_60MHz_slant_m"] / 1e3:.1f} km (slant)')
                ax0.axhline(hs['noise_floor_60MHz_rad2'], color=_SERIES[2], lw=1.5, ls='--', label='fitted floor N')
        if cv or cv_all:
            ax0.set_xscale('log')
            ax0.set_yscale('log')
            ax0.legend(fontsize=7, loc='upper left')
        else:
            ax0.text(0.5, 0.5, 'no joint fit across subbands', ha='center', va='center', fontsize=9, color=_MUTED,
                     transform=ax0.transAxes)
            ax0.set_xticks([])
            ax0.set_yticks([])
        ax0.set_xlabel('baseline length (m)', fontsize=8, color=_MUTED)
        ax0.set_ylabel('D at 60 MHz, slant (rad$^2$)', fontsize=8, color=_MUTED)
        ax0.set_title(f'{s["source"]}: {status}', fontsize=8.5, color=_INK, loc='left')
        per = [e for e in s.get('subbands', []) if e.get('curve')]
        for i, e in enumerate(per):
            col = _SEQ[min(int(i * len(_SEQ) / max(len(per), 1)), len(_SEQ) - 1)]
            rr = [b['r_med'] for b in e['curve']]
            dd = [b['D'] * (e['freq_mean_hz'] / REFERENCE_FREQ_HZ) ** 2 for b in e['curve']]
            ax1.plot(rr, dd, '-', color=col, lw=1.5, label=e['band'] if (i == 0 or i == len(per) - 1) else None)
        if per:
            ax1.set_xscale('log')
            ax1.set_yscale('log')
            ax1.legend(fontsize=7, title='subband (light = low)', title_fontsize=7, loc='upper left')
        else:
            ax1.text(0.5, 0.5, 'no subband curves', ha='center', va='center', fontsize=9, color=_MUTED, transform=ax1.transAxes)
        ax1.set_xlabel('baseline length (m)', fontsize=8, color=_MUTED)
        ax1.set_ylabel('subband D x (nu / 60 MHz)$^2$ (rad$^2$)', fontsize=8, color=_MUTED)
        ab = [b for b in s.get('curve_60MHz_angle_bins', []) if 600 <= b['r_med'] <= 2400]
        if ab and s.get('beta'):
            th = np.array([b['th_med'] for b in ab])
            v = np.array([b['D'] / b['r_med'] ** s['beta'] for b in ab])
            ax2.plot(th, v / np.median(v), 'o', ms=4, color=_SERIES[0], label='bins 0.6-2.4 km')
            an = s.get('anisotropy') or {}
            if 'psi_deg' in an:
                ax2.axvline(an['psi_deg'], color=_SERIES[1], lw=2, label=f'psi {an["psi_deg"]:.0f} deg, q {an["q"]:.1f}')
            ax2.set_yscale('log')
            ax2.legend(fontsize=7, loc='upper left')
        else:
            ax2.text(0.5, 0.5, 'no anisotropy fit', ha='center', va='center', fontsize=9, color=_MUTED, transform=ax2.transAxes)
            ax2.set_yticks([])
        ax2.set_xlim(0, 180)
        ax2.set_title('field direction not drawn: no IGRF model', fontsize=8, color=_MUTED, loc='right')
        ax2.set_xlabel('baseline position angle (deg east of north)', fontsize=8, color=_MUTED)
        ax2.set_ylabel('D / r^beta, relative to median', fontsize=8, color=_MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, format='png', dpi=90, facecolor=fig.get_facecolor())
    plt.close(fig)


# =================================================================================================================================
# commands
# =================================================================================================================================
def fit_hour(paths, out_dir, positions_file=None, decisions=None, no_exclusions=False, plot=True, reduced_bytes=None,
             third_order=False, block_instrument_terms=False, refused_subbands=None, window_input=None):
    """Fit one hour from its reduced band-hours.  ``reduced_bytes`` ({path: bytes}): reduced products not yet on disk; they are
    placed together with the hour's products, so a refusal anywhere leaves nothing of this hour from this run - except when every
    subband is excluded by data_decisions.csv: then no hour product will exist, and the reduced products are placed before the
    refusal.
    ``window_input``: a dict that receives what the night's 6-hour windows need of this hour, once its products are placed."""
    reduced_bytes = reduced_bytes or {}
    reduced = [read_reduced(p, reduced_bytes.get(p)) for p in paths]
    enu = pos_prov = None
    if positions_file:
        pos = positions_from_file(positions_file)
        enu, pos_prov = antenna_enu(pos, reduced[0]['arrays']['antenna_indices'], positions_file)
    bands = [r['band'] for r in reduced]
    excl = exclusion_status(reduced[0]['lst'], reduced[0]['date'], bands, decisions, no_exclusions)
    wi = {} if window_input is not None else None
    if set(bands) <= set(excl.get('excluded_subbands', ())):
        place_together(reduced_bytes)
    rec = analyze_hour(reduced, enu, pos_prov, excl, third_order=third_order, block_instrument_terms=block_instrument_terms,
                       refused_subbands=refused_subbands, window_input=wi)
    dsts = write_hour(rec, out_dir, plot=plot, extra=reduced_bytes)
    if wi is not None:                             # only an hour whose products are placed enters a window
        window_input.update(wi)
    return rec, dsts


def find_peel_files(folders):
    """Sky peel-solution files in each folder, in <folder>/peeling_solutions/ and in <folder>/<band>/peeling_solutions/ (no
    deeper search: no recursive walks on Lustre)."""
    out = []
    for f in folders:
        pats = [os.path.join(f, '*_sky.npz'), os.path.join(f, 'peeling_solutions', '*_sky.npz'),
                os.path.join(f, '*', 'peeling_solutions', '*_sky.npz')]
        for p in pats:
            out.extend(glob.glob(p))
    out = sorted(set(os.path.abspath(p) for p in out))
    return [p for p in out if PEEL_NAME_RE.match(os.path.basename(p))]


def _refused_entry(path, err):
    """A band-hour left out after a refused reduction: its band (from the file name, when it has the peel-file form), input
    path and reason."""
    m = PEEL_NAME_RE.match(os.path.basename(path))
    return {'band': m.group('band') if m else None, 'input': os.path.abspath(path), 'reason': str(err)}


def run(folders, out_dir, positions_file=None, decisions=None, no_exclusions=False, workers=1, plot=True, log=print,
        third_order=False, block_instrument_terms=False):
    """Every hour found in the folders: reduce each band-hour, fit each hour, and per night build the 6-hour windows of the
    hours fitted (night_windows) and write one table.  A band-hour whose
    reduction is refused is left out of its hour, which is fitted from the remaining subbands; the record and the night table
    list it (refused_subbands) and nothing of it is written (review 2026-12-08: one bad file lost an hour's 11 good subbands).
    An hour's reduced products and hour products are placed together after its fit, so a refused fit, or an hour with no
    band-hour left, refuses the hour with nothing of it written by this run (the reduced products are kept when the reason is that
    every subband is excluded: fit_hour); an earlier run's record of the hour stays, and the
    night table reports the refusal with its reason beside that record's values.  A night that is refused its table and
    windows (night_records) is logged and gets neither from this run; the run goes on with its other nights
    (_finish_night_of_a_run).  Returns the number of refusals (hours and band-hours) when every night got its table;
    otherwise REFUSES at the end (NightsRefused), listing the refused nights and their records."""
    files = find_peel_files(folders)
    if not files:
        _refuse(f'no <band>_<date>_<LST>_sky.npz files in {folders}')
    for f in files:
        if os.path.realpath(os.path.dirname(f)) == os.path.realpath(out_dir):
            _refuse(f'--out {out_dir} is an input folder: give a separate output directory')
    hours = {}
    for f in files:
        m = PEEL_NAME_RE.match(os.path.basename(f))
        hours.setdefault((m.group('date'), m.group('lst')), []).append(f)
    red_dir = os.path.join(out_dir, 'reduced')
    rows_by_night, inputs_by_night, refused_by_night, refused_nights = {}, {}, {}, []
    refused = 0
    order = sorted(hours.items())
    for n_hour, ((date, lst), fl) in enumerate(order):
        t0 = time.time()
        bad = []
        try:
            bands = [PEEL_NAME_RE.match(os.path.basename(x)).group('band') for x in fl]
            if len(set(bands)) != len(bands):
                _refuse(f'LST {lst} {date}: a subband appears in more than one folder ({sorted(bands)})')
            # every band-hour is reduced in memory; a refused band-hour is left out (listed, nothing of it written); the
            # reduced products are placed with the hour's products at the end, so a refused fit leaves nothing of the hour
            # from this run (an earlier run's record stays)
            results = []
            if workers > 1:
                from concurrent.futures import ProcessPoolExecutor
                with ProcessPoolExecutor(max_workers=min(workers, 6)) as ex:
                    futs = [(x, ex.submit(_reduce_worker, x, red_dir, positions_file)) for x in fl]
                    for x, fu in futs:
                        try:
                            results.append(fu.result())
                        except DiffScaleRefusal as e:
                            bad.append(_refused_entry(x, e))
            else:
                cache = {}
                for x in fl:
                    try:
                        results.append(reduce_in_memory(x, red_dir, positions_file, cache))
                    except DiffScaleRefusal as e:
                        bad.append(_refused_entry(x, e))
            for _, _, summ in results:
                log(f'reduced {summ["band"]} {date} {lst}: {summ["snapshots"]} snapshots, {summ["total_s"]} s')
            for e in bad:
                refused += 1
                log(f'REFUSED band-hour {e["band"]} {date} {lst} (left out of the hour; nothing of it written): {e["reason"]}')
            if not results:
                _refuse(f'LST {lst} {date}: no band-hour survived its content checks: '
                        + '; '.join(f'{e["band"]}: {e["reason"]}' for e in bad))
            reduced_bytes = {p: raw for p, raw, _ in results}
            wi = {}
            rec, dsts = fit_hour(list(reduced_bytes), out_dir, positions_file, decisions, no_exclusions, plot, reduced_bytes,
                                 third_order, block_instrument_terms, bad, wi)
            inputs_by_night.setdefault(date, []).append(wi)
            row = night_row(rec, os.path.basename(dsts['record']))
            log(f'hour {lst} {date}: {rec["status_text"]}; all subbands: {rec["status_all_subbands"]} ({time.time() - t0:.0f} s)')
        except DiffScaleRefusal as e:
            refused += 1
            row = dict(date=date, lst=lst, status='refused', refusal=str(e), reasons=str(e),
                       refused_subbands=json.dumps(bad))
            refused_by_night.setdefault(date, []).append({'lst': lst, 'reason': str(e)})
            log(f'REFUSED hour {lst} {date} (no hour product written by this run): {e}')
        rows_by_night.setdefault(date, []).append(row)
        if n_hour + 1 == len(order) or order[n_hour + 1][0][0] != date:        # the night is complete
            _finish_night_of_a_run(refused_nights, out_dir, date, rows_by_night[date], inputs_by_night.pop(date, []),
                                   refused_by_night.pop(date, []), folders, log)
    return _end_of_a_run(refused_nights, len(rows_by_night), refused)


def find_reduced_files(folders):
    """Reduced band-hour products (diffscaleReduced_*.npz) in each folder and in <folder>/reduced/ (no deeper search)."""
    out = []
    for f in folders:
        for p in (os.path.join(f, TARGETS['reduced'] + '_*.npz'), os.path.join(f, 'reduced', TARGETS['reduced'] + '_*.npz')):
            out.extend(glob.glob(p))
    return sorted(set(os.path.abspath(p) for p in out))


def refit(folders, out_dir, positions_file=None, decisions=None, no_exclusions=False, plot=True, log=print, third_order=False,
          block_instrument_terms=False):
    """Fit and tabulate every hour from folders of reduced products, without the peel solutions (review 2026-12-08: under
    Gregg's decision 2 most nights keep only the reduced product).  Hours are grouped by the date and LST stored in each
    product; each hour is fitted and written as by 'run' (the reduced products are read, never rewritten), and per night the
    6-hour windows are built and one table is written.  A refused hour writes nothing of it; an earlier record stays and the night table reports the refusal.
    A night that is refused its table and windows (night_records) is logged and gets neither from this run; the run goes on
    with its other nights (_finish_night_of_a_run).  Returns the number of refused hours when every night got its table;
    otherwise REFUSES at the end (NightsRefused), listing the refused nights and their records."""
    files = find_reduced_files(folders)
    if not files:
        _refuse(f'no {TARGETS["reduced"]}_*.npz files in {folders} or their reduced/ folders')
    for f in files:
        if os.path.realpath(os.path.dirname(f)) == os.path.realpath(out_dir):
            _refuse(f'--out {out_dir} holds the reduced inputs: give a separate output directory (or their parent)')
    hours = {}
    for f in files:
        try:
            with open(f, 'rb') as fh:                 # an ordinary read (no memory map on Lustre); only two scalars are parsed
                with np.load(io.BytesIO(fh.read()), allow_pickle=False) as z:
                    key = (str(z['date']), str(z['lst']))
        except Exception as e:                         # any failure to read a product refuses the command
            _refuse(f'{f}: not a readable reduced product ({e}); nothing was written')
        hours.setdefault(key, []).append(f)
    rows_by_night, inputs_by_night, refused_by_night, refused_nights = {}, {}, {}, []
    refused = 0
    order = sorted(hours.items())
    for n_hour, ((date, lst), fl) in enumerate(order):
        t0 = time.time()
        try:
            wi = {}
            rec, dsts = fit_hour(fl, out_dir, positions_file, decisions, no_exclusions, plot, None, third_order,
                                 block_instrument_terms, window_input=wi)
            inputs_by_night.setdefault(date, []).append(wi)
            row = night_row(rec, os.path.basename(dsts['record']))
            log(f'hour {lst} {date}: {rec["status_text"]}; all subbands: {rec["status_all_subbands"]}; from {len(fl)} reduced subbands '
                f'({time.time() - t0:.0f} s)')
        except DiffScaleRefusal as e:
            refused += 1
            row = dict(date=date, lst=lst, status='refused', refusal=str(e), reasons=str(e))
            refused_by_night.setdefault(date, []).append({'lst': lst, 'reason': str(e)})
            log(f'REFUSED hour {lst} {date} (no hour product written by this run): {e}')
        rows_by_night.setdefault(date, []).append(row)
        if n_hour + 1 == len(order) or order[n_hour + 1][0][0] != date:        # the night is complete
            _finish_night_of_a_run(refused_nights, out_dir, date, rows_by_night[date], inputs_by_night.pop(date, []),
                                   refused_by_night.pop(date, []), folders, log)
    return _end_of_a_run(refused_nights, len(rows_by_night), refused)


def _finish_night_of_a_run(refused_nights, out_dir, date, rows, inputs, refused, folders, log):
    """The end of one night of ``run`` or ``refit``: the gate on the night's records (night_records), then finish_night.
    A refusal by the gate is that NIGHT's alone (review 2026-12-09: it left the loop over the hours, so one such record
    ended a run over several nights at that night, while its message spoke of that night's table only).  It is logged and
    appended to ``refused_nights`` ({date, reason}); nothing of that night's table and 6-hour windows is written (the gate
    comes before either), and the run goes on with its other nights.  _end_of_a_run refuses at the end with the list.
    Only the gate's refusal is taken here: it is the one refusal of a night's end that is known to come before any write."""
    try:
        records = night_records(out_dir, date)
    except DiffScaleRefusal as e:
        refused_nights.append({'date': date, 'reason': str(e)})
        log(f'REFUSED night {date} (its table and 6-hour windows are not written; the run goes on with its other nights): {e}')
        return
    finish_night(out_dir, date, rows, inputs, refused, folders, log, records)


def _end_of_a_run(refused_nights, n_nights, refused):
    """The end of ``run`` and ``refit``, after every night was handled: the number of refusals (band-hours and hours) when
    every night got its table and windows; otherwise a refusal (NightsRefused, exit code 3) that lists the refused nights,
    each with the reason that names its records."""
    if not refused_nights:
        return refused
    raise NightsRefused(
        f'the table and 6-hour windows of {len(refused_nights)} of the {n_nights} night(s) of this run are not written '
        '(earlier ones stay as they are).  Every other night of the run has its table and windows, and every hour the run '
        'fitted has its products.'
        + (f'  The run also refused {refused} band-hour(s) or hour(s), named in its log.' if refused else '')
        + '  The refused night(s) and their records: ' + '  |  '.join(e['reason'] for e in refused_nights),
        refused_nights, refused)


def finish_night(out_dir, date, rows, inputs, refused, folders, log=print, records=None):
    """The end of one night of a run: its 6-hour windows (night_windows, written by write_windows) from the hours this run
    fitted (``inputs``, their window inputs) and refused (``refused``: [{lst, reason}]), then the night's table with the
    window columns beside the hourly ones.  The table's gate on the night's records (night_records) is applied first, and
    the table is made from the records it read, so a night that is refused has nothing of its windows and table written
    and keeps its earlier window record and table, both.  ``records``: what night_records returned, when the caller has
    applied the gate already; ``run`` and ``refit`` do, and take its refusal per night (_finish_night_of_a_run)."""
    if records is None:
        records = night_records(out_dir, date)
    wrec, cols = night_windows(date, inputs, refused, log)
    write_windows(out_dir, wrec, log)
    return write_night_table(out_dir, date, rows, folders, log, cols, records)


NIGHT_UNKNOWN_REFUSES = ('Its night cannot be told, so it refuses the table and 6-hour windows of every night in this folder '
                         '(nothing of those is written; earlier ones stay as they are): move it out of the folder')


def night_records(out_dir, date):
    """The hour records of one night in out_dir, {file name: record}, for the night's table.  REFUSES, naming the records,
    when a record of that night was written under another RECORD_SCHEMA (review 2026-12-09: such a record was left out of
    the table without a word - its hour missing from the night, or a refused hour shown without the earlier record that
    stands).  This version does not tabulate a record of another schema, and a table without the hour would hide that the
    record is there.  A record that cannot be read, or is not an hour record with a date, refuses as well: its night
    cannot be told, so it refuses every night of the folder.  Records of other nights are not this night's concern, and the
    refusal is this night's alone: ``run`` and ``refit`` go on with their other nights and refuse at their end with the
    list of the refused nights (NightsRefused)."""
    out, other = {}, []
    for path in sorted(glob.glob(os.path.join(out_dir, TARGETS['record'] + '_Full_*.json'))):
        try:
            with open(path, encoding='utf-8') as f:
                rec = json.load(f)
        except (OSError, ValueError) as e:
            _refuse(f'night {date}: hour record {path} unreadable ({e}).  {NIGHT_UNKNOWN_REFUSES}')
        if not isinstance(rec, dict) or not rec.get('date'):
            _refuse(f'night {date}: hour record {path} is not an hour record with a date.  {NIGHT_UNKNOWN_REFUSES}')
        if rec['date'] != date:
            continue
        if rec.get('schema') != RECORD_SCHEMA:
            other.append(f'{os.path.basename(path)} (LST {rec.get("lst")}, record schema {rec.get("schema")})')
        out[os.path.basename(path)] = rec
    if other:
        _refuse(f'night {date}: {len(other)} hour record(s) in {out_dir} of a record schema other than this version\'s '
                f'({RECORD_SCHEMA}): {"; ".join(other)}.  This night\'s table and 6-hour windows are not written (earlier ones '
                'stay as they are); run and refit go on with their other nights and end with exit code 3 and the list of '
                'the refused nights.  Fit these hours again with this version (an hour\'s record is replaced by its new '
                'one), or move the named records out of the folder')
    return out


def write_night_table(out_dir, date, run_rows, folders, log=print, windows=None, records=None):
    """One table per night: a row for every hour record of that date in out_dir (this run's and earlier runs'), with this
    run's refusals (night_records: a record of that night under another RECORD_SCHEMA refuses the table, by name;
    ``records``: what night_records returned, when the caller has applied the gate already, as finish_night does).
    ``windows`` ({lst: the hour's window columns}, night_windows): the 6-hour-window value of the window
    each hour is in, beside the hourly values; an hour this run did not fit has no window (NOT_FITTED_BY_THIS_RUN).  A refused hour with an earlier record keeps that record's row and values (the record file stays), with
    the refusal and its reason in the 'refusal' column; a refused hour with no record has a row of status 'refused'.  Rows
    are in time order (UTC start), so the hour-to-hour behavior of the values reads down the table; a refused hour has no UTC span and follows
    the timed rows in LST order.  The table's name carries its number of hours, so a table of the same night with another
    count is superseded: it is removed after the new one is placed (it is this tool's own summary, rebuilt from the
    records)."""
    from exopipe.phase3.core import placement
    rows = {}
    for name, rec in (night_records(out_dir, date) if records is None else records).items():
        rows[rec['lst']] = night_row(rec, name)
    for r in run_rows:
        if r['status'] == 'refused':
            old = rows.get(r['lst'])
            if old is not None:                   # the earlier record stays; its row carries this run's refusal
                why = r.get('refusal') or r.get('reasons')
                r = dict(old, refusal=f'this run refused the hour; the earlier record {old["record"]} stands: {why}')
            rows[r['lst']] = r
    for lst, r in rows.items():
        r.update((windows or {}).get(lst) or {f'window{WINDOW_HOURS}h_status': NOT_FITTED_BY_THIS_RUN})
        r.update({k: extrapolated(r.get(v)) for k, v in NIGHT_EXTRAPOLATED.items()})
    ordered = sorted(rows.values(), key=lambda r: (not r.get('utc_start'), r.get('utc_start') or '', r['lst']))
    name = product_name('night', None, date=date, n_hours=len(ordered), ext='.csv')
    prov = {'product': 'diffractive scale, night table', 'record_schema': RECORD_SCHEMA, 'code': _code_version(fit=True), 'created_utc': _utcnow(),
            'folders': [os.path.abspath(f) for f in folders], 'settings': _settings(fit=True), 'scale_definition': SCALE_DEFINITION}
    text = _csv_text(NIGHT_COLUMNS, ordered, prov)
    dst = os.path.join(out_dir, name)
    with placement.atomic(dst, tag='diffscale') as tmp:
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(text)
    _supersede(out_dir, name, date, '.csv', log)
    log(f'night table {dst} ({len(ordered)} hours)')
    return dst


def no_hugepage_madvise():
    """numpy's huge-page madvise stalls in the kernel on these nodes (review 2026-12-08: reducing 5 sources took 25.9 s with
    it and 6.0 s without; the same as NUMPY_MADVISE_HUGEPAGE=0).  Turned off for this process when this numpy has the switch
    (numpy >= 1.20); returns whether it did."""
    f = getattr(getattr(getattr(np, 'core', None), 'multiarray', None), '_set_madvise_hugepage', None)
    if f is None:
        return False
    f(False)
    return True


def main(argv=None):
    no_hugepage_madvise()
    ap = argparse.ArgumentParser(prog='python -m exopipe.phase1.diffractive_scale',
                                 description='Ionospheric phase structure function and diffractive scale per hour from sky peel '
                                             'solutions (<band>_<date>_<LST>_sky.npz, schema 2).')
    sp = ap.add_subparsers(dest='cmd', required=True)
    for name, hlp in (('reduce', 'reduce band-hour peel-solution files'), ('fit', 'fit one hour from its reduced files'),
                      ('run', 'reduce and fit every hour in folders of peel solutions'),
                      ('refit', 'fit and tabulate every hour in folders of reduced products (no peel solutions needed)')):
        p = sp.add_parser(name, help=hlp)
        p.add_argument('inputs', nargs='+', help={'reduce': 'sky peel-solution files', 'fit': 'reduced .npz files of one hour',
                                                  'run': 'folders holding peel solutions',
                                                  'refit': 'folders holding diffscaleReduced_*.npz (or a reduced/ folder of '
                                                           'them)'}[name])
        p.add_argument('--out', required=True, help='output directory (never an input folder)')
        p.add_argument('--positions', help='antenna positions CSV (index,x_m,y_m,z_m ITRF or index,east_m,north_m,up_m), '
                                           'e.g. tests/fixtures/ovro_lwa_352_antenna_positions_itrf.csv in this repository '
                                           '(the 352 antennas in ITRF); default: the ANTENNA subtable of the bandpass table '
                                           'named in the peel metadata')
        if name in ('fit', 'run', 'refit'):
            p.add_argument('--decisions', help='data_decisions.csv for the exclusions (default: the pipeline\'s)')
            p.add_argument('--no-exclusions', action='store_true', help='leave no subband out and record no exclusion status (outside '
                                                                        'the pipeline)')
            p.add_argument('--no-plot', action='store_true', help='skip the PNG diagnostic')
            p.add_argument('--third-order', action='store_true',
                           help='fit the nu^-3 term (for study; off by default): per antenna and snapshot, where the antenna '
                                f'has {THIRD_ORDER_MIN_SUBBANDS} or more valid subbands, one of them below '
                                f'{THIRD_ORDER_BELOW_HZ / 1e6:.0f} MHz')
            p.add_argument('--block-instrument-terms', action='store_true',
                           help="hold each antenna's instrumental delay and constant per 10-minute block (the design's "
                                'version; default: once per hour)')
        if name == 'run':
            p.add_argument('--workers', type=int, default=1, help='parallel band-hour reductions (at most 6 on Lustre)')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'reduce':   # all inputs reduced in memory first; the good ones placed together, the refused ones listed
            cache = {}
            res, bad = [], []
            for x in a.inputs:
                try:
                    res.append(reduce_in_memory(x, a.out, a.positions, cache))
                except DiffScaleRefusal as e:
                    bad.append(_refused_entry(x, e))
            files = {}
            for d, raw, _ in res:
                if d in files:
                    _refuse(f'two inputs reduce to the same product {d}')
                files[d] = raw
            if files:
                place_together(files)
            for _, _, summ in res:
                print(json.dumps(summ))
            for e in bad:
                print(json.dumps({'refused': e['input'], 'band': e['band'], 'reason': e['reason']}))
                print(f'REFUSED: {e["input"]} (nothing of it written): {e["reason"]}', file=sys.stderr)
            return REFUSED_EXIT_CODE if bad else 0
        if a.cmd == 'fit':
            rec, dsts = fit_hour(a.inputs, a.out, a.positions, a.decisions, a.no_exclusions, not a.no_plot,
                                 third_order=a.third_order, block_instrument_terms=a.block_instrument_terms)
            c = rec['combined']
            h = rec['headline']                    # quoted first; after status_all_subbands: the fit over all subbands
            print(json.dumps({'status': rec['status'], 'status_text': rec['status_text'], 'headline': {k: h[k] for k in (
                                  'fit', 'sources', 'subbands', 'subbands_left_out', 'D1km_60MHz_vertical_rad2',
                                  *_keys('{}_m'), 'beta')},
                              'products': dsts, 'status_all_subbands': rec['status_all_subbands'], 'n_sources': c.get('n_sources'),
                              'D1km_60MHz_vertical_rad2': c.get('D1km_60MHz_vertical_rad2'),
                              'r_diff_60MHz_m': c.get('r_diff_60MHz_m'), 'beta': c.get('beta')}, default=_json_default))
            return 0
        if a.cmd == 'refit':
            n = refit(a.inputs, a.out, a.positions, a.decisions, a.no_exclusions, not a.no_plot, third_order=a.third_order,
                      block_instrument_terms=a.block_instrument_terms)
            return REFUSED_EXIT_CODE if n else 0
        n = run(a.inputs, a.out, a.positions, a.decisions, a.no_exclusions, a.workers, not a.no_plot, third_order=a.third_order,
                block_instrument_terms=a.block_instrument_terms)
        return REFUSED_EXIT_CODE if n else 0
    except DiffScaleRefusal as e:
        print(f'REFUSED: {e}', file=sys.stderr)
        return REFUSED_EXIT_CODE


if __name__ == '__main__':
    sys.exit(main())
