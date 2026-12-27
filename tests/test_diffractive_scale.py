"""The diffractive-scale step (exopipe/phase1/diffractive_scale.py, design DIFFRACTIVE_SCALE_STEP_DESIGN_20261208.md, Gregg's
decisions of 2026-12-08), data-free.

Synthetic ionospheric screens: a sum of random Fourier modes with a von Karman spectrum (vk_power): the power law whose
infinite screen has D(r) = (r_eff / r_diff)^beta at 60 MHz, flattening at an explicit outer scale SCREEN_L0_M (480 km, 200
times the 2.4 km array); elliptical contours (q, psi); wavelengths from 2 m to 30 L0; frozen flow at 100-200 m/s, sampled every 10.031 s for an hour at the 352 real antenna positions
(tests/fixtures/ovro_lwa_352_antenna_positions_itrf.csv).  The screen's TEC becomes peel-solution Jones matrices per subband
channel (-K TEC / nu), with a common phase per channel and snapshot (the array's absolute TEC and the solver's free phase),
per-antenna gain amplitudes and leakage, a constant phase per antenna and channel (the calibration hour), a slow instrumental
delay drift (DELAY_DRIFT_NS rms over the hour), a real hour's 45 flagged antennas (the identity matrix), unsolved snapshots
(NaN) and thermal noise.

References.  T1, the ideal measurement: the structure function of the screen's own TEC at the antennas after each antenna's
hour mean is subtracted, binned and fitted exactly as the step does it.  The step must recover T1 within TOL (it measures what
the data can show).  EXPECTED: the analytic expectation of the same, conditional on the screen's modes (T1 scatters about it,
TOL_EXPECTED).  SCREEN: the finite screen's own structure function, no mean subtracted (screen_target_D, the integral of the
von Karman spectrum over the generator's k range, at each pair's r_eff), binned and fitted the same way: the generator's
target.  EXPECTED / SCREEN is what the hour mean takes off (a few percent at an outer scale of 480 km; the outer-scale table
in test_generator_matches_its_finite_screen).  INPUT, the power-law parameters, is not the screen's D: at beta 1.89 a finite
outer scale removes about half of the infinite power law's D(1 km).

Run: python tests/test_diffractive_scale.py   (TMPDIR on /fast for scratch)
"""
import glob
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from exopipe.common import config as cfg                  # noqa: E402
from exopipe.phase1 import diffractive_scale as ds        # noqa: E402

POSITIONS_CSV = os.path.join(ROOT, 'tests', 'fixtures', 'ovro_lwa_352_antenna_positions_itrf.csv')
DATE, LST = '2024-12-22', '03h'
T_FIRST_UNIX_S = 1734842889.9228103 + 0.3        # 0.3 s after the start of LST 03h on 2024-12-22 (exclusions.interval_slots)
SPACING_S = 10.031                                # the real snapshot spacing (s)
N_SNAP = 358                                      # one hour of snapshots (the real files hold 357-358)
# The screens are von Karman (an explicit outer scale L0, the spectrum flattening below k0 = 2 pi / L0); 480 km is 200 times
# the 2.4 km array.  Modes span k0 / 30 (below it the spectrum carries no structure-function power that matters: k^4) to
# 2 pi / 2 m.  The screen's own D(r) is computed for this finite screen (screen_target_D), not from the power law.
SCREEN_L0_M = 480.0e3
SCREEN_K_MIN_PER_K0 = 1.0 / 30.0
SCREEN_K_MAX = 2 * math.pi / 2.0                  # rad/m
N_MODES = 2000
CH_PER_BAND = 4                                   # channels per subband in the synthetic files (the real files have 48)
BANDS_LOW = ['18MHz', '27MHz', '36MHz', '46MHz', '55MHz', '64MHz', '73MHz', '82MHz']   # lowest below 40 MHz: nu^-3 term on
BANDS_HIGH = ['41MHz', '50MHz', '59MHz', '69MHz', '78MHz']
# Tolerances of the step against T1 (the ideal measurement of the same screen)
TOL = {'beta': 0.05, 'ln_r_diff': 0.10, 'D1km_rel': 0.05, 'q_rel': 0.15, 'psi_deg': 8.0}
# The ideal measurement T1 against the analytic expectation of the hour-mean-subtracted screen (expected_D): a single
# realization of the modes scatters about it (the anisotropic screen's single realization lies 13% below in D(1 km))
TOL_EXPECTED = {'beta': 0.15, 'ln_r_diff': 0.40, 'D1km_rel': 0.40}
# The analytic expectation after the hour-mean subtraction against the finite screen's own D(1 km): at an outer scale of
# 480 km and 100-200 m/s the hour mean takes off 2-6% (outer-scale table, test_generator_matches_its_finite_screen)
TOL_SCREEN = (-0.10, 0.02)
# The step against T1 at a realistic noise floor (thermal noise 0.02 of the gain per Jones element and channel: a floor of
# ~3.6e-5 rad^2 at 60 MHz, 2.5% of D(1 km)); the floor hides the short baselines, so beta comes from the longer ones
TOL_NOISE = {'beta': 0.15, 'ln_r_diff': 0.35, 'D1km_rel': 0.05, 'curve_rel': 0.10}
NOISE_LOW = 0.001
# Slow instrumental delay drift: each antenna's delay changes linearly over the hour, rms over antennas (ns).  0.02 ns is the
# order of a long cable's thermal delay change in an hour (an assumption: OVRO-LWA's drift has not been measured).  The
# ensemble uses 0.1 ns as a stress case; with noise this low it biases the fitted beta by -0.01 to -0.07 (2026-12-08).
DELAY_DRIFT_NS = 0.02
# The 45 antennas flagged (identity Jones matrices at every channel and snapshot) in the real sky solutions of 50 MHz, LST 03h,
# 2024-12-22 (Run_GSIbacklog_v1, read 2026-12-08): the synthetic hours use this real hour's antenna flags
FLAGGED_REAL = [0, 10, 17, 29, 37, 38, 41, 42, 44, 52, 56, 66, 69, 76, 92, 98, 109, 126, 143, 152, 166, 169, 182, 191, 197, 198,
                208, 220, 224, 236, 243, 244, 246, 248, 280, 287, 289, 296, 297, 300, 301, 304, 309, 334, 338]

_SCRATCH = tempfile.mkdtemp(prefix='test_diffractive_scale_')
REPORT = []


# =================================================================================================================================
# synthetic data
# =================================================================================================================================
def positions():
    pos = ds.positions_from_file(POSITIONS_CSV)
    enu, _ = ds.antenna_enu(pos, np.arange(352), POSITIONS_CSV)
    return pos, enu


def integral_beta(beta):
    """I = int_0^inf x^(-beta-1) (1 - J0(x)) dx = 2^-beta Gamma(1 - beta/2) / (beta Gamma(1 + beta/2))."""
    return 2.0 ** -beta * math.gamma(1 - beta / 2) / (beta * math.gamma(1 + beta / 2))


def vk_power(k, beta, r_diff60_m, L0_m):
    """Phase power per ln k (rad^2 at 60 MHz) of a von Karman screen: r_diff^-beta k^2 (k^2 + k0^2)^(-(beta+2)/2) / I(beta),
    k0 = 2 pi / L0.  Far above k0 it is the power law whose infinite screen has D(r) = (r / r_diff)^beta; below k0 it falls
    as k^2."""
    k0 = 2 * math.pi / L0_m
    return r_diff60_m ** -beta * k ** 2 * (k ** 2 + k0 ** 2) ** (-(beta + 2) / 2) / integral_beta(beta)


def screen_k_range(L0_m):
    return 2 * math.pi / L0_m * SCREEN_K_MIN_PER_K0, SCREEN_K_MAX


def screen_target_D(r, beta, r_diff60_m, L0_m=SCREEN_L0_M, n=40000):
    """The finite screen's own structure function (no mean subtracted; the ensemble over the modes' phases and directions),
    rad^2 at 60 MHz: D(r) = int P(k) (1 - J0(k r)) dln k over the generator's k range, P = vk_power."""
    from scipy.special import j0
    k1, k2 = screen_k_range(L0_m)
    lnk = np.linspace(math.log(k1), math.log(k2), n)
    w = vk_power(np.exp(lnk), beta, r_diff60_m, L0_m) * (lnk[1] - lnk[0])
    r = np.atleast_1d(np.asarray(r, float))
    out = np.empty(r.shape)
    for i, rr in enumerate(r.ravel()):
        out.ravel()[i] = float(np.sum(w * (1 - j0(np.exp(lnk) * rr))))
    return out


def screen_modes(beta, r_diff60_m, q=1.0, psi_deg=0.0, speed_mps=150.0, dir_deg=60.0, seed=0, L0_m=SCREEN_L0_M,
                 n_modes=N_MODES):
    """A frozen-flow von Karman screen with outer scale L0_m as random Fourier modes: one random direction per logarithmic
    |k| shell over screen_k_range, amplitude a (rad at 60 MHz) with a^2 = vk_power(k) dlnk.  Its structure function (the
    ensemble over phases and directions) is screen_target_D(r_eff), which approaches (r_eff / r_diff)^beta only for
    r_eff << L0 (for beta 1.89 and L0 480 km it is about half that at 1 km: the large scales a power law would add are not
    there); r_eff^2 = u1^2 / q + q u2^2 with u1 along psi (deg east of north, the direction of least phase change); drift
    speed_mps toward dir_deg (deg east of north)."""
    rng = np.random.default_rng(seed)
    k_lo, k_hi = screen_k_range(L0_m)
    lnk = np.linspace(math.log(k_lo), math.log(k_hi), n_modes)
    dlnk = lnk[1] - lnk[0]
    lnk = lnk + rng.uniform(-0.5, 0.5, n_modes) * dlnk
    k = np.exp(lnk)
    a = np.sqrt(vk_power(k, beta, r_diff60_m, L0_m) * dlnk)
    ang = rng.uniform(0, np.pi, n_modes)
    k1, k2 = k * np.cos(ang) / math.sqrt(q), k * np.sin(ang) * math.sqrt(q)      # the elliptical screen
    ps = math.radians(psi_deg)
    e1, e2 = np.array([math.sin(ps), math.cos(ps)]), np.array([math.cos(ps), -math.sin(ps)])
    kv = k1[:, None] * e1[None] + k2[:, None] * e2[None]                         # (M, 2) in east, north (rad/m)
    vd = math.radians(dir_deg)
    return dict(kv=kv, a=a, k=k, ph0=rng.uniform(0, 2 * np.pi, n_modes),
                v=speed_mps * np.array([math.sin(vd), math.cos(vd)]),
                params=dict(beta=beta, r_diff60_m=r_diff60_m, q=q, psi_deg=psi_deg, L0_m=L0_m))


def r_eff(enu, q=1.0, psi_deg=0.0):
    """Per antenna pair (A, A): the baseline length in the screen's isotropic frame, sqrt(u1^2 / q + q u2^2) (m)."""
    ps = math.radians(psi_deg)
    d = enu[:, None, :2] - enu[None, :, :2]
    u1 = d[..., 0] * math.sin(ps) + d[..., 1] * math.cos(ps)
    u2 = d[..., 0] * math.cos(ps) - d[..., 1] * math.sin(ps)
    return np.sqrt(u1 ** 2 / q + q * u2 ** 2)


def screen_D_pairs(enu, modes):
    """The finite screen's own D per antenna pair (A, A), rad^2 at 60 MHz: screen_target_D at each pair's r_eff."""
    p = modes['params']
    re = r_eff(enu, p['q'], p['psi_deg'])
    rg = np.logspace(-1, 4.5, 600)
    Dg = screen_target_D(rg, p['beta'], p['r_diff60_m'], p['L0_m'])
    return np.interp(np.log(np.maximum(re, rg[0])), np.log(rg), Dg) * (re > 0)


def modes_D_pairs(enu, modes):
    """This realization's modes, no mean subtracted, ensemble over the phases only (A, A): sum_m a_m^2 (1 - cos k_m . r)."""
    w = modes['a'] ** 2
    E = np.exp(1j * (enu[:, :2] @ modes['kv'].T))
    return w.sum() - ((E * w[None, :]) @ E.conj().T).real


def screen_tec(enu, times_s, modes):
    """TEC (TECU) of the screen at the antennas, (A, T): sum_m a_m cos(k_m . (x - v t) + phase_m) at 60 MHz, as TEC."""
    ex = np.exp(1j * (enu[:, :2] @ modes['kv'].T + modes['ph0'][None, :])) * modes['a'][None, :]     # (A, M)
    et = np.exp(-1j * (modes['kv'] @ modes['v'])[:, None] * (np.asarray(times_s) - times_s[0])[None, :])  # (M, T)
    return -(ex @ et).real * ds.REFERENCE_FREQ_HZ / ds.K_RAD_HZ_PER_TECU


def expected_D(enu, times_s, modes):
    """The ensemble expectation (over the modes' random phases) of the hour-mean-subtracted structure function of this
    screen's modes, per antenna pair (A, A), rad^2 at 60 MHz: sum_m a_m^2 (1 - |<exp(-i omega_m t)>_t|^2) (1 - cos k_m . r).
    The factor (1 - |mu|^2) is the share of a mode that survives each antenna's hour-mean subtraction."""
    om = modes['kv'] @ modes['v']
    t = np.asarray(times_s) - times_s[0]
    mu = np.exp(-1j * om[:, None] * t[None, :]).mean(axis=1)
    w = modes['a'] ** 2 * (1 - np.abs(mu) ** 2)
    E = np.exp(1j * (enu[:, :2] @ modes['kv'].T))
    return w.sum() - ((E * w[None, :]) @ E.conj().T).real


def band_channels(band, n=CH_PER_BAND):
    lo, hi = cfg.SUBBAND_FREQ_HZ[band]['lo'], cfg.SUBBAND_FREQ_HZ[band]['hi']
    return lo + (np.arange(n) + 0.5) * (hi - lo) / n


def make_gains(tec, freqs, rng, bp_phase=None, flagged=(), unsolved=(), noise=0.02, dispersive=True, common=True,
               delay_drift_ns=None, gain_seed=None):
    """Jones matrices (4, A, C, T) complex64 of one source from the TEC (A, T): exp(i phi) diag(gx, gy) plus leakage and
    noise; phi = -K TEC / nu (dispersive) or the same phase at 60 MHz scaled as nu (a non-dispersive test source).
    bp_phase (A, C): a constant per-antenna, per-channel phase.  delay_drift_ns (A,): each antenna's instrumental delay change
    over the hour (ns), linear in time.  flagged: antennas set to the identity (every channel and
    snapshot); unsolved: snapshots set to NaN.  gain_seed: the antennas' own gains and leakages (amplitudes, the Y phase)
    are drawn from this seed instead of rng, so that several hours of one subband can share them (class Night)."""
    A, T = tec.shape
    C = len(freqs)
    f = np.asarray(freqs)[None, :, None]
    if dispersive:
        ph = -ds.K_RAD_HZ_PER_TECU * tec[:, None, :] / f
    else:                                                          # the same phase at 60 MHz, proportional to nu
        ph = -ds.K_RAD_HZ_PER_TECU * tec[:, None, :] / ds.REFERENCE_FREQ_HZ * (f / ds.REFERENCE_FREQ_HZ)
    if common:                                                     # common to all antennas: absolute TEC + solver phase
        ph = ph + (-ds.K_RAD_HZ_PER_TECU * 0.3 * np.sin(np.arange(T) / 50.0)[None, None, :] / f
                   + rng.uniform(-np.pi, np.pi, (1, 1, T)))
    if bp_phase is not None:
        ph = ph + bp_phase[:, :, None]
    if delay_drift_ns is not None:                                 # slow instrumental delay: linear over the hour, per antenna
        tt = (np.arange(T) - (T - 1) / 2) / T
        ph = ph + 2 * np.pi * f * 1e-9 * (delay_drift_ns[:, None] * tt[None, :])[:, None, :]
    rg = rng if gain_seed is None else np.random.default_rng(gain_seed)
    gx = 0.66 * (1 + 0.1 * rg.standard_normal(A))[:, None, None]
    gy = 0.62 * (1 + 0.1 * rg.standard_normal(A))[:, None, None] * np.exp(1j * rg.uniform(-0.3, 0.3, A))[:, None, None]
    leak = 0.04 * np.exp(1j * rg.uniform(-np.pi, np.pi, (2, A)))[:, :, None, None]
    e = np.exp(1j * ph)
    g = np.empty((4, A, C, T), np.complex128)
    g[0] = e * gx
    g[1] = e * gx * leak[0]
    g[2] = e * gy * leak[1]
    g[3] = e * gy
    g += noise * 0.66 / math.sqrt(2) * (rng.standard_normal(g.shape) + 1j * rng.standard_normal(g.shape))
    for a in flagged:
        g[:, a] = np.array([1, 0, 0, 1])[:, None, None]
    for t in unsolved:
        g[..., t] = np.nan
    return g.astype(np.complex64)


def times_mjd_s(n=N_SNAP):
    return T_FIRST_UNIX_S + ds.MJD_UNIX_OFFSET_S + SPACING_S * np.arange(n)


def peel_arrays(band, sources, n_snap=N_SNAP, bp_table='/nonexistent/bandpass.B.flagged'):
    """The arrays of one schema-2 sky peel-solution file.  sources: list of dict(name, gains (4, A, C, T), solved (T,),
    elevation (T,))."""
    S = len(sources)
    _, A, C, T = sources[0]['gains'].shape
    meta = {'band': band, 'date': DATE, 'run_label': 'synthetic', 'sky_model': 'synthetic', 'rfi_model': None,
            'bp_table': bp_table, 'xy_table': None, 'peel': {'maxiter': 5, 'tolerance': 1e-4, 'peeliter': 3},
            'schema_version': 2, 'stage': 'sky', 'routine': 'zest', 'gain_axes': ds.GAIN_AXES, 'gains_dtype': 'complex64',
            'convergence_flags_available': True, 'n_ms': T}
    solved = np.array([s['solved'] for s in sources])
    return dict(gains=np.stack([s['gains'] for s in sources]), elevation_deg=np.array([s['elevation'] for s in sources]),
                solved=solved, accepted=solved.copy(), converged=solved.copy(), niters=np.full((S, T), 3, np.int64),
                backstop_reverted=np.zeros(T, bool), source_indices=np.arange(S), source_names=np.array([s['name'] for s in sources]),
                antenna_indices=np.arange(A), frequencies_hz=band_channels(band, C), times_mjd_seconds=times_mjd_s(T),
                ms_names=np.array(['%03d' % i for i in range(T)]), jones_order=np.array(ds.JONES_ORDER),
                metadata_json=np.array(json.dumps(meta)))


def write_peel_file(folder, band, arrays):
    d = os.path.join(folder, band, 'peeling_solutions')
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f'{band}_{DATE}_{LST}_sky.npz')
    with open(p, 'wb') as f:
        np.savez(f, **arrays)
    return p


def reduced_product(a, band, enu, lst=LST, bandpass_table=None):
    """The arrays of a peel file (peel_arrays) reduced in memory into what ds.read_reduced returns (the file round trip is
    covered by the command-line test)."""
    red = ds.reduce_gains(a['gains'], a['solved'])
    fm, i1, i3 = ds.frequency_terms(a['frequencies_hz'], red['chan_weight'])
    arr = dict(red, freq_mean_hz=fm, inv_freq_mean=i1, inv_freq3_mean=i3, frequencies_hz=a['frequencies_hz'],
               times_mjd_seconds=a['times_mjd_seconds'], elevation_deg=a['elevation_deg'], solved=a['solved'],
               converged=a['converged'], source_names=a['source_names'], antenna_indices=a['antenna_indices'],
               positions_enu_m=enu)
    prov = {'input': {'path': f'synthetic/{band}', 'sha256': '0' * 64}, 'bandpass_table': bandpass_table, 'peel_settings': {},
            'antenna_positions': {'source': 'synthetic'}}
    return dict(path=f'synthetic/{band}', sha256='0' * 64, band=band, date=DATE, lst=lst, prov=prov, arrays=arr,
                names=[str(x) for x in a['source_names']])


class Hour:
    """One synthetic hour: sources over subbands; reduced in memory into what ds.read_reduced returns (the file round trip
    is covered by the command-line test)."""

    def __init__(self, bands, screens, seed=1, unsolved_frac=0.03, bp=True, noise=NOISE_LOW, delay_drift_rms_ns=DELAY_DRIFT_NS):
        self.pos, self.enu = positions()
        self.rng = np.random.default_rng(seed)
        A = self.enu.shape[0]
        self.t = times_mjd_s()
        self.flagged = np.array(FLAGGED_REAL)
        self.delay_drift = self.rng.normal(0.0, delay_drift_rms_ns, A) if delay_drift_rms_ns else None
        self.screens = screens
        self.modes, self.tec, self.elev, self.unsolved = {}, {}, {}, {}
        for sc in screens:
            self.modes[sc['name']] = screen_modes(**sc['screen'])
            self.tec[sc['name']] = screen_tec(self.enu, self.t, self.modes[sc['name']])
            self.elev[sc['name']] = np.linspace(sc.get('el0', 55.0), sc.get('el1', 62.0), N_SNAP)
            self.unsolved[sc['name']] = np.sort(self.rng.choice(N_SNAP, int(unsolved_frac * N_SNAP), replace=False))
        self.bp = {b: self.rng.uniform(-np.pi, np.pi, (A, CH_PER_BAND)) if bp else None for b in bands}
        self.bands = bands
        self.noise = noise

    def arrays(self, band, drop=(), extra_unsolved=None):
        src = []
        for sc in self.screens:
            if sc['name'] in drop:
                continue
            uns = self.unsolved[sc['name']]
            if extra_unsolved and sc['name'] in extra_unsolved:
                uns = np.union1d(uns, extra_unsolved[sc['name']])
            solved = np.ones(N_SNAP, bool)
            solved[uns] = False
            noise = self.noise(sc['name'], band) if callable(self.noise) else self.noise
            g = make_gains(self.tec[sc['name']], band_channels(band), self.rng, self.bp[band], self.flagged, uns, noise,
                           sc.get('dispersive', True), delay_drift_ns=self.delay_drift)
            src.append(dict(name=sc['name'], gains=g, solved=solved, elevation=self.elev[sc['name']]))
        return peel_arrays(band, src)

    def reduced(self, band, arrays):
        return reduced_product(arrays, band, self.enu)

    def record(self, drop=None, extra_unsolved=None, third_order=False, block_terms=False):
        """drop: {band: [source names absent from that subband's file]}; extra_unsolved: {band: {source: snapshots}};
        third_order: the --third-order option; block_terms: the --block-instrument-terms option."""
        red = [self.reduced(b, self.arrays(b, (drop or {}).get(b, ()), (extra_unsolved or {}).get(b))) for b in self.bands]
        return ds.analyze_hour(red, third_order=third_order, block_instrument_terms=block_terms)

    def _use_valid(self, name):
        A = self.enu.shape[0]
        use = np.ones(A, bool)
        use[self.flagged] = False
        valid = np.ones((A, N_SNAP), bool)
        valid[:, self.unsolved[name]] = False
        return use, valid

    def truth(self, name):
        """T1, the ideal measurement: the step's binning and fits applied to the screen's own TEC (milli-TECU) at the unflagged
        antennas over the solved snapshots, each antenna's hour mean subtracted."""
        use, valid = self._use_valid(name)
        x = self.tec[name] / ds.TEC_SCALE
        r, th = ds.pair_geometry(self.enu)
        bins = ds._source_curve_D60(x, valid, use, r)
        fit = ds.fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins])
        bins2 = ds._source_curve_D60(x, valid, use, r, th=th, angle_bins=True)
        fita = ds.fit_power_law([b['r_med'] for b in bins2], [b['D'] for b in bins2],
                                th=[math.radians(b['th_med']) for b in bins2])
        return {'beta': fit['beta'], 'r_diff_60MHz_slant_m': fit['r_diff_m'], 'D1km': ds.interp_at(bins)[0], 'bins': bins,
                'q': fita.get('q'), 'psi_deg': fita.get('psi_deg')}

    def expected(self, name):
        """The analytic expectation for this screen's modes after the hour-mean subtraction, binned and fitted the same way."""
        use, valid = self._use_valid(name)
        return binned_fit(expected_D(self.enu, self.t[valid[0]], self.modes[name]), self.enu, use)

    def screen(self, name):
        """SCREEN: the finite screen's own structure function (screen_target_D per pair, no mean subtracted), binned and
        fitted the same way: the target this generator's screen has before any measurement."""
        use, _ = self._use_valid(name)
        return binned_fit(screen_D_pairs(self.enu, self.modes[name]), self.enu, use)


NIGHT_LSTS = ['03h', '04h', '05h', '06h', '07h', '08h', '09h', '10h']
NIGHT_BP_TABLE = '/nonexistent/calibration_2024-12-22_02h.B.flagged'
NIGHT_GRADIENT_MTECU_PER_KM = 2.0  # amplitude of the swinging east-west TEC gradient of the synthetic night (milli-TECU per km)
NIGHT_DELAY_STEP_NS = 0.05       # rms change of each antenna's instrumental delay from one hour to the next (ns)


class Night:
    """Contiguous synthetic hours of ONE screen that keeps drifting through them (one source, 'SynNight'), each hour made
    as Jones matrices and reduced on its own, as the hours of a night are: the solver's free phase and the array reference
    are each hour's own.  Every antenna has the same gains and the same bandpass phase per channel in all hours (one
    bandpass table), a different instrumental delay each hour (NIGHT_DELAY_STEP_NS rms), and the source sets from el[0] to
    el[1].  gradient_mtecu_per_km: a TEC gradient toward the east that swings as a sine of this amplitude with a 4-hour
    period is added to the screen (a slow, large change of every antenna's hour mean: several radians at the lowest
    subbands).  dispersive=False: the source's phase scales as nu (make_gains).  .inputs are the hours' window inputs
    (ds.analyze_hour), .records their hour records."""

    def __init__(self, bands, screen, seed=1, hours=6, noise=NOISE_LOW, unsolved_frac=0.03, el=(62.0, 30.0),
                 gradient_mtecu_per_km=0.0, dispersive=True):
        _, self.enu = positions()
        rng = np.random.default_rng(seed)
        A = self.enu.shape[0]
        n = hours * N_SNAP
        self.t = T_FIRST_UNIX_S + ds.MJD_UNIX_OFFSET_S + SPACING_S * np.arange(n)
        self.modes = screen_modes(**screen)
        self.tec = screen_tec(self.enu, self.t, self.modes)                    # (A, hours * N_SNAP), one screen
        if gradient_mtecu_per_km:
            swing = np.sin(2 * np.pi * (self.t - self.t[0]) / (4 * 3600.0))
            self.tec = self.tec + gradient_mtecu_per_km * ds.TEC_SCALE * (self.enu[:, 0] / 1000.0)[:, None] * swing[None, :]
        self.elev = np.linspace(el[0], el[1], n)
        self.solved = np.ones(n, bool)
        bp = {b: rng.uniform(-np.pi, np.pi, (A, CH_PER_BAND)) for b in bands}
        self.inputs, self.records = [], []
        for h in range(hours):
            sl = slice(h * N_SNAP, (h + 1) * N_SNAP)
            uns = np.sort(rng.choice(N_SNAP, int(unsolved_frac * N_SNAP), replace=False))
            self.solved[h * N_SNAP + uns] = False
            dtau = rng.normal(0.0, NIGHT_DELAY_STEP_NS, A)
            red = []
            for b in bands:
                f = band_channels(b)
                g = make_gains(self.tec[:, sl], f, rng, bp[b] + 2 * np.pi * f[None, :] * 1e-9 * dtau[:, None], FLAGGED_REAL,
                               uns, noise, dispersive, gain_seed=[seed, bands.index(b)])
                a = peel_arrays(b, [dict(name='SynNight', gains=g, solved=self.solved[sl], elevation=self.elev[sl])])
                a['times_mjd_seconds'] = self.t[sl]
                red.append(reduced_product(a, b, self.enu, NIGHT_LSTS[h], NIGHT_BP_TABLE))
            wi = {}
            self.records.append(ds.analyze_hour(red, window_input=wi))
            self.inputs.append(wi)

    def truth(self, hour_means_removed=False):
        """The window's true value: the step's binning and fit applied to the screen's own TEC (milli-TECU) at the unflagged
        antennas over the solved snapshots of all hours, each antenna's WINDOW mean subtracted (hour_means_removed: each
        antenna's mean of every hour subtracted instead - what the hourly values measure together)."""
        A = self.enu.shape[0]
        use = np.ones(A, bool)
        use[FLAGGED_REAL] = False
        valid = np.broadcast_to(self.solved[None, :], self.tec.shape)
        x = self.tec / ds.TEC_SCALE
        if hour_means_removed:
            x = x.copy()
            for h in range(len(self.inputs)):
                sl = slice(h * N_SNAP, (h + 1) * N_SNAP)
                x[:, sl] -= x[:, sl][:, self.solved[sl]].mean(axis=1, keepdims=True)
        r, _ = ds.pair_geometry(self.enu)
        bins = ds._source_curve_D60(x, valid, use, r)
        fit = ds.fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins])
        return {'beta': fit['beta'], 'r_diff_60MHz_slant_m': fit['r_diff_m'], 'D1km': ds.interp_at(bins)[0]}


def binned_fit(D, enu, use):
    """A per-pair D (A, A) binned and fitted as the step does: fitted beta, r_diff at 60 MHz, D(1 km)."""
    r, _ = ds.pair_geometry(enu)
    bins = ds.binned(D, np.full(D.shape, 1000.0), r, use)
    fit = ds.fit_power_law([b['r_med'] for b in bins], [b['D'] for b in bins])
    return {'beta': fit['beta'], 'r_diff_60MHz_slant_m': fit['r_diff_m'], 'D1km': ds.interp_at(bins)[0]}


def _src(rec, name):
    return next(s for s in rec['sources'] if s['source'] == name)


def _psi_diff(a, b):
    return abs(((a - b + 90.0) % 180.0) - 90.0)


def check_recovery(label, rec, hour, name, tol=TOL, check_aniso=False):
    """The step's values for source ``name`` against T1 (within ``tol``); T1 against the analytic expectation (within
    TOL_EXPECTED); the analytic expectation against the finite screen's own values (SCREEN, within TOL_SCREEN: what the
    hour-mean subtraction takes off).  The power-law parameters the screen was made from (INPUT) are reported."""
    s = _src(rec, name)
    tr, ex, sv = hour.truth(name), hour.expected(name), hour.screen(name)
    sc = next(x for x in hour.screens if x['name'] == name)['screen']
    assert s['admitted'], (label, s['reasons'])
    db = s['beta'] - tr['beta']
    dl = math.log(s['r_diff_60MHz_slant_m'] / tr['r_diff_60MHz_slant_m'])
    dd = s['D1km_60MHz_slant_rad2'] / tr['D1km'] - 1
    line = (f'{label}: INPUT (von Karman) beta {sc["beta"]:.2f}, r_diff {sc["r_diff60_m"] / 1e3:.1f} km at 60 MHz, outer scale '
            f'{sc.get("L0_m", SCREEN_L0_M) / 1e3:.0f} km, q {sc.get("q", 1.0):.1f}, psi {sc.get("psi_deg", 0.0):.0f} deg, drift '
            f'{sc.get("speed_mps", 150):.0f} m/s, noise {hour.noise} | SCREEN (its own D, no mean subtracted): beta '
            f'{sv["beta"]:.3f}, r_diff {sv["r_diff_60MHz_slant_m"] / 1e3:.2f} km, D(1 km) {sv["D1km"]:.3e} rad^2 | EXPECTED '
            f'after the hour-mean subtraction: beta {ex["beta"]:.3f}, r_diff {ex["r_diff_60MHz_slant_m"] / 1e3:.2f} km, '
            f'D(1 km) {ex["D1km"]:.3e} rad^2 | T1: beta {tr["beta"]:.3f}, r_diff {tr["r_diff_60MHz_slant_m"] / 1e3:.2f} km, '
            f'D(1 km) {tr["D1km"]:.3e} rad^2 | STEP: beta {s["beta"]:.3f} (+/- {s["beta_err_formal"]:.3f} formal, '
            f'{s["beta_err_jackknife"]:.3f} jackknife), r_diff {s["r_diff_60MHz_slant_m"] / 1e3:.2f} km, D(1 km) '
            f'{s["D1km_60MHz_slant_rad2"]:.3e} rad^2, floor {s["noise_floor_60MHz_rad2"]:.1e} rad^2 | STEP - T1: beta {db:+.3f}, '
            f'ln r_diff {dl:+.3f}, D(1 km) {dd:+.2%} | EXPECTED / SCREEN D(1 km) {ex["D1km"] / sv["D1km"] - 1:+.2%}')
    if check_aniso:
        an = s['anisotropy']
        line += (f' | ANISOTROPY step q {an["q"]:.2f}, psi {an["psi_deg"]:.1f} deg; T1 q {tr["q"]:.2f}, psi '
                 f'{tr["psi_deg"]:.1f} deg')
    REPORT.append(line)
    assert abs(db) <= tol['beta'], line
    assert abs(dl) <= tol['ln_r_diff'], line
    assert abs(dd) <= tol['D1km_rel'], line
    assert abs(tr['beta'] - ex['beta']) <= TOL_EXPECTED['beta'], line
    assert abs(math.log(tr['r_diff_60MHz_slant_m'] / ex['r_diff_60MHz_slant_m'])) <= TOL_EXPECTED['ln_r_diff'], line
    assert abs(tr['D1km'] / ex['D1km'] - 1) <= TOL_EXPECTED['D1km_rel'], line
    assert TOL_SCREEN[0] <= ex['D1km'] / sv['D1km'] - 1 <= TOL_SCREEN[1], line
    if check_aniso:
        assert abs(an['q'] / tr['q'] - 1) <= TOL['q_rel'], line
        assert _psi_diff(an['psi_deg'], tr['psi_deg']) <= TOL['psi_deg'], line
        assert _psi_diff(an['psi_deg'], sc['psi_deg']) <= 2 * TOL['psi_deg'], line
    return s, tr


_CACHE = {}


def hour_iso():
    """beta 1.89 (Mevius et al. 2016's mean), r_diff 20 km at 60 MHz, 150 m/s: 8 subbands 18-82 MHz (the nu^-3 term off, the
    default)."""
    if 'iso' not in _CACHE:
        h = Hour(BANDS_LOW, [dict(name='SynIso', screen=dict(beta=1.89, r_diff60_m=20e3, speed_mps=150, dir_deg=60, seed=11))])
        _CACHE['iso'] = (h, h.record())
    return _CACHE['iso']


# =================================================================================================================================
# tests
# =================================================================================================================================
def test_a_constant_bandpass_phase_cancels_exactly():
    """A constant phase per antenna and channel (the calibration hour's term) changes nothing in the reduced product: the
    reduction is covariant (module docstring), so the phasors agree to rounding.  The design text's plain array-mean
    reference, channel-averaged and then hour-mean subtracted, is computed beside it to show what the test would catch."""
    pos, enu = positions()
    rng = np.random.default_rng(5)
    A = enu.shape[0]
    t = times_mjd_s()
    tec = screen_tec(enu, t, screen_modes(beta=1.89, r_diff60_m=10e3, seed=3))
    freqs = band_channels('36MHz')
    flagged = rng.choice(A, 30, replace=False)
    unsolved = np.sort(rng.choice(N_SNAP, 10, replace=False))
    g0 = make_gains(tec, freqs, rng, None, flagged, unsolved, noise=0.02)
    bp = rng.uniform(-np.pi, np.pi, (A, len(freqs)))
    keep = np.ones(A, bool)
    keep[flagged] = False
    g1 = g0.copy()
    g1[:, keep] = (g0[:, keep].astype(np.complex128) * np.exp(1j * bp[keep])[None, :, :, None]).astype(np.complex64)
    solved = np.ones((1, N_SNAP), bool)
    solved[0, unsolved] = False
    r0, r1 = ds.reduce_gains(g0[None], solved), ds.reduce_gains(g1[None], solved)
    assert np.array_equal(r0['n_valid'], r1['n_valid']) and np.array_equal(r0['ref_antenna'], r1['ref_antenna'])
    assert np.array_equal(r0['chan_weight'], r1['chan_weight'])
    dmax = float(np.max(np.abs(r0['phasor'].astype(complex) - r1['phasor'].astype(complex))))
    ok = np.abs(r0['phasor']) > 0
    dph = float(np.max(np.abs(np.angle(r0['phasor'][ok] * np.conj(r1['phasor'][ok])))))

    def naive(g):                                  # the design text: plain array mean, channel average, then hour mean
        gg = g.astype(np.complex128)
        fin = np.isfinite(gg).all(axis=0)
        ident = (gg[0] == 1) & (gg[1] == 0) & (gg[2] == 0) & (gg[3] == 1)
        v = fin & ~ident
        gg = np.where(v[None], gg, 0)
        gg = gg / np.where(v, np.sqrt((np.abs(gg) ** 2).sum(axis=0)), 1)[None]
        R = gg.sum(axis=1) / np.maximum(v.sum(axis=0), 1)[None]
        p = (gg * np.conj(R)[:, None]).sum(axis=0)
        u = np.where(v, p / np.where(np.abs(p) > 0, np.abs(p), 1), 0).mean(axis=1)
        m = u.sum(axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.angle(u * np.conj(m / np.abs(m))[:, None])
    n0, n1 = naive(g0), naive(g1)
    okn = keep[:, None] & solved[0][None, :]
    dnaive = float(np.max(np.abs(_wrap(n0[okn] - n1[okn]))))
    REPORT.append(f'bandpass phase (uniform in -pi..pi per antenna and channel, 36 MHz, noise 0.02): reduced phasors differ by '
                  f'at most {dmax:.1e} (phase {dph:.1e} rad); the design text\'s plain-mean reference would differ by up to '
                  f'{dnaive:.2f} rad')
    assert dmax <= 2e-6 and dph <= 1e-5, (dmax, dph)
    assert dnaive > 1e-2, dnaive
    assert np.isfinite(r0['xy_var'][0, keep]).all() and np.allclose(r0['xy_var'], r1['xy_var'], rtol=1e-4, atol=1e-9,
                                                                       equal_nan=True)


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# The outer-scale table (review of 2026-12-08, isotropic beta 1.89, r_diff 10 km at 150 MHz, 1-hour window): the hour-mean-
# subtracted D(1 km) against the screen's own D(1 km), at 100-200 m/s.  The two rows reproduced here, with margin:
OUTER_SCALE_ROWS = {100.0e3: (-0.03, 0.0), 480.0e3: (-0.075, -0.01)}     # reviewer: -1 to -2%; -3 to -6%


def test_generator_matches_its_finite_screen():
    """The von Karman generator against the target it claims: (1) its modes' sum_m a_m^2 (1 - J0(k_m r)) against
    screen_target_D (the integral) at 10 m - 2.4 km; (2) one realization's own structure function (no mean, ensemble over
    the phases) against the target per pair, binned and fitted, isotropic and q 2; (3) the outer-scale table: the
    expectation after the hour-mean subtraction against the realization's own D(1 km) at L0 100 and 480 km, 100 and 200 m/s
    (four realizations each, random drift direction)."""
    from scipy.special import j0
    _, enu = positions()
    use = np.ones(enu.shape[0], bool)
    use[FLAGGED_REAL] = False
    rd60 = 10.0e3 * (60 / 150) ** (2 / 1.89)
    rr = np.array([10.0, 100.0, 1000.0, 2400.0])
    m = screen_modes(1.89, rd60, seed=4)
    disc = np.array([np.sum(m['a'] ** 2 * (1 - j0(m['k'] * x))) for x in rr])
    tgt = screen_target_D(rr, 1.89, rd60)
    rel = disc / tgt - 1
    assert np.all(np.abs(rel) <= 0.01), rel
    pl = (1000.0 / rd60) ** 1.89
    lines = [f'generator: von Karman, L0 480 km, beta 1.89, r_diff {rd60 / 1e3:.2f} km at 60 MHz: modes vs integral D at '
             f'10 m / 100 m / 1 km / 2.4 km {", ".join(f"{x:+.2%}" for x in rel)}; the finite screen\'s D(1 km) is '
             f'{tgt[2]:.3e} rad^2, {tgt[2] / pl:.3f} of the infinite power law\'s {pl:.3e}']
    for q, psi in ((1.0, 0.0), (2.0, 30.0)):
        mm = screen_modes(1.89, rd60, q=q, psi_deg=psi, seed=5)
        own = binned_fit(modes_D_pairs(enu, mm), enu, use)
        scr = binned_fit(screen_D_pairs(enu, mm), enu, use)
        lines.append(f'  q {q:.0f}: one realization\'s own D (no mean) vs the target: D(1 km) {own["D1km"] / scr["D1km"] - 1:+.2%}, '
                     f'beta {own["beta"] - scr["beta"]:+.3f}, ln r_diff {math.log(own["r_diff_60MHz_slant_m"] / scr["r_diff_60MHz_slant_m"]):+.3f}')
        assert abs(own['D1km'] / scr['D1km'] - 1) <= 0.03 and abs(own['beta'] - scr['beta']) <= 0.03, lines[-1]
    t = times_mjd_s()
    for L0, (lo, hi) in OUTER_SCALE_ROWS.items():
        cells = []
        for v in (100.0, 200.0):
            ratios = []
            for i in range(4):
                rng = np.random.default_rng(int(L0 / 1e3) * 10 + int(v) + i)
                mm = screen_modes(1.89, rd60, L0_m=L0, speed_mps=v, dir_deg=float(rng.uniform(0, 360)),
                                  seed=int(rng.integers(1 << 30)))
                ratios.append(binned_fit(expected_D(enu, t, mm), enu, use)['D1km'] /
                              binned_fit(modes_D_pairs(enu, mm), enu, use)['D1km'] - 1)
            cells.append(f'{v:.0f} m/s {np.mean(ratios):+.2%} (range {min(ratios):+.2%} to {max(ratios):+.2%})')
            assert lo <= np.mean(ratios) <= hi, (L0, v, ratios)
        lines.append(f'  outer scale {L0 / 1e3:.0f} km, hour-mean-subtracted / own D(1 km) - 1: ' + '; '.join(cells))
    REPORT.append('\n'.join(lines))


def test_recovers_an_isotropic_screen_beta_1_89():
    h, rec = hour_iso()
    s, _ = check_recovery('isotropic, 8 subbands 18-82 MHz', rec, h, 'SynIso')
    # the nu^-3 term is off by default (review 2026-12-08), and each record says so
    assert rec['third_order_requested'] is False and rec['third_order_term'] is False
    # the delay and constant are held once per hour by default (review 2026-12-08), and each record says so
    assert rec['instrument_terms'] == s['tec_fit']['instrument_terms'] == 'once per hour' and rec['refused_subbands'] == []
    assert s['third_order_term'] is False and s['tec_fit']['e3_rms_rad_60MHz'] is None
    assert rec['status'] == 'measured' and rec['combined']['n_sources'] == 1 and not rec['combined']['reasons']
    # the second fit, subbands above 40 MHz only (46-82 MHz here), recovers the same screen
    a = s['above_40MHz']
    assert a['admitted'] and a['subbands'] == ['46MHz', '55MHz', '64MHz', '73MHz', '82MHz'], (a['reasons'], a['subbands'])
    assert abs(a['D1km_60MHz_slant_rad2'] / s['D1km_60MHz_slant_rad2'] - 1) < 0.05 and abs(a['beta'] - s['beta']) < 0.05
    assert rec['combined_above_40MHz']['status'] == 'measured'
    REPORT.append(f'second fit (46-82 MHz) on the isotropic hour: D(1 km) {a["D1km_60MHz_slant_rad2"]:.4e} rad^2, beta '
                  f'{a["beta"]:.3f}; all subbands: {s["D1km_60MHz_slant_rad2"]:.4e} rad^2, beta {s["beta"]:.3f}')


def test_recovers_an_anisotropic_screen():
    h = Hour(BANDS_LOW, [dict(name='SynAniso', screen=dict(beta=5 / 3, r_diff60_m=8e3, q=2.0, psi_deg=30.0, speed_mps=120,
                                                           dir_deg=200, seed=12))], seed=2)
    check_recovery('anisotropic q 2 psi 30 deg', h.record(), h, 'SynAniso', check_aniso=True)


def test_recovers_without_the_third_order_term():
    h = Hour(BANDS_HIGH, [dict(name='SynHigh', screen=dict(beta=1.5, r_diff60_m=30e3, speed_mps=200, dir_deg=120, seed=22))],
             seed=3)
    rec = h.record()
    s, _ = check_recovery('5 subbands 41-78 MHz (no nu^-3 term)', rec, h, 'SynHigh')
    assert rec['third_order_term'] is False and s['tec_fit']['e3_rms_rad_60MHz'] is None
    a = s['above_40MHz']                     # every subband is above 40 MHz: the second fit is the first
    assert a['subbands'] == BANDS_HIGH and a['D1km_60MHz_slant_rad2'] == s['D1km_60MHz_slant_rad2'] and a['beta'] == s['beta']


def test_the_third_order_option_and_its_per_antenna_rule():
    """--third-order (off by default, review 2026-12-08): the nu^-3 term is fitted per antenna and snapshot, only where the
    antenna has THIRD_ORDER_MIN_SUBBANDS valid subbands with one below 40 MHz.  An antenna valid only above 40 MHz (like
    correlator antenna 289 on LST 01h 2024-12-22, valid at 64-82 MHz, which fitted 14.8 rad rms with the term) gets no term
    and its dT is exact; with the option the isotropic screen is still recovered."""
    bands = BANDS_LOW
    nu = np.array([float(np.mean(band_channels(b))) for b in bands])
    low = np.array([cfg.SUBBAND_FREQ_HZ[b]['lo'] < ds.THIRD_ORDER_BELOW_HZ for b in bands])
    rng = np.random.default_rng(5)
    A, T = 4, 36
    block = np.repeat(np.arange(6), 6)
    tec = rng.normal(0.0, 2.0, (A, T))                                    # milli-TECU
    dphi = -ds.K_RAD_HZ_PER_TECU * ds.TEC_SCALE * tec[None] / nu[:, None, None]
    w = np.ones_like(dphi)
    w[low, 2] = 0.0                                                       # antenna 2: valid only above 40 MHz (5 subbands)
    w[:, 3] = 0.0
    w[[0, 4, 5], 3] = 1.0                                                 # antenna 3: 3 valid subbands, one low
    args = (dphi, w, 1 / nu, nu, 1 / nu ** 3, block)
    on = ds.tec_fit(*args, True, low)
    off = ds.tec_fit(*args, False, low)
    assert on['third'][[0, 1]].all() and not on['third'][[2, 3]].any() and not off['third'].any()
    assert np.isnan(on['e3'][2]).all() and np.isfinite(on['e3'][0]).all()
    for tf in (on, off):
        assert tf['valid'].all()
        assert np.max(np.abs(tf['dT'][2] - tec[2])) < 1e-3, np.max(np.abs(tf['dT'][2] - tec[2]))
        assert np.max(np.abs(tf['dT'][3] - tec[3])) < 1e-3, np.max(np.abs(tf['dT'][3] - tec[3]))
    h, _ = hour_iso()
    rec = h.record(third_order=True)
    s, _ = check_recovery('isotropic, 8 subbands 18-82 MHz, --third-order', rec, h, 'SynIso')
    assert rec['third_order_requested'] is True and rec['third_order_term'] is True and s['third_order_term'] is True
    tfr = s['tec_fit']
    assert tfr['third_order_antennas'] == s['antennas_used'] and tfr['third_order_fraction_of_antenna_snapshots'] > 0.99, tfr
    REPORT.append(f'--third-order: e3 rms {tfr["e3_rms_rad_60MHz"]:.2e} rad at 60 MHz on a screen with no third-order term; an '
                  f'antenna valid only above 40 MHz gets no term and its dT is exact to '
                  f'{np.max(np.abs(on["dT"][2] - tec[2])):.1e} milli-TECU')


def test_instrument_terms_per_block_on_request():
    """--block-instrument-terms (the design's version): each antenna's delay and constant per 10-minute block instead of once
    per hour.  The same screen is recovered either way; the record and the night row say which was used, and the
    non-dispersive diagnostic (the per-block instrumental phase) is given only with the per-block terms."""
    h, rec0 = hour_iso()
    rec = h.record(block_terms=True)
    s, _ = check_recovery('isotropic, 8 subbands 18-82 MHz, --block-instrument-terms', rec, h, 'SynIso')
    s0 = _src(rec0, 'SynIso')
    assert rec['instrument_terms'] == s['tec_fit']['instrument_terms'] == 'per 10-minute block'
    assert ds.night_row(rec, 'x.json')['instrument_terms'] == 'per 10-minute block'
    assert ds.night_row(rec0, 'x.json')['instrument_terms'] == 'once per hour'
    assert np.isfinite(s['nondispersive_D1km_60MHz_rad2']) and 'nondispersive_reason' not in s
    REPORT.append(f'instrument terms: D(1 km, 60 MHz, slant) {s0["D1km_60MHz_slant_rad2"]:.4e} rad^2 once per hour, '
                  f'{s["D1km_60MHz_slant_rad2"]:.4e} per 10-minute block; beta {s0["beta"]:.3f} and {s["beta"]:.3f}')

def test_errors_suited_to_a_median_and_from_the_full_covariance():
    """A bin's error is an order-statistic error of its median (review 2026-12-08: 1.2533 std / sqrt(n) overstated it up to
    1000-fold when one antenna's pairs were 1000 times the median); the formal errors of D(1 km) and r_diff come from the full
    covariance of the fitted parameters and match the scatter over repeated fits; a failed covariance gives NaN, never 0."""
    rng = np.random.default_rng(17)
    meds, errs = [], []
    for _ in range(400):
        x = rng.exponential(1.0, 300)
        meds.append(np.median(x))
        errs.append(ds.median_error(x))
    ratio_med = float(np.mean(errs) / np.std(meds))
    x = rng.exponential(1.0, 300)
    y = x.copy()
    y[:10] = 1000.0 * np.median(x)                                      # one bad antenna's pairs
    assert 0.85 <= ratio_med <= 1.2, ratio_med
    assert ds.median_error(y) < 1.5 * ds.median_error(x) and 1.2533 * np.std(y, ddof=1) / math.sqrt(len(y)) > 100 * ds.median_error(y)
    # repeated fits of a power law with a floor and 5% log-normal scatter per bin
    r = np.sqrt(ds.bin_edges()[:-1] * ds.bin_edges()[1:])
    truth = (r / 12e3) ** 1.8 + 1e-4
    lnD, eD, sep = [], [], []
    lnR, eR = ({q: [] for q in ds.SCALES} for _ in range(2))                  # r_diff at 60 MHz and at each quoted frequency
    for _ in range(300):
        D = truth * np.exp(rng.normal(0.0, 0.05, len(r)))
        f = ds.fit_power_law(r, D)
        v, e = ds.fit_D_at(f)
        lnD.append(math.log(v))
        eD.append(e / v)
        for q, freq in ds.SCALES.items():
            value, rel = ds.rdiff_at(f, freq)
            lnR[q].append(math.log(value))
            eR[q].append(rel)
        P = (1000.0 / f['r_diff_m']) ** f['beta']
        sep.append(math.hypot(f['beta'] * f['ln_r_diff_err'], math.log(1000.0 / f['r_diff_m']) * f['beta_err']) * P / v)
    kD, kR = float(np.median(eD) / np.std(lnD)), {q: float(np.median(eR[q]) / np.std(lnR[q])) for q in ds.SCALES}
    assert 0.7 <= kD <= 1.4 and all(0.7 <= k <= 1.4 for k in kR.values()), (kD, kR)
    f = ds.fit_power_law(r, truth)
    assert f['beta_err'] != 0.0 and len(f['parameter_names']) == 3
    bad = dict(f, cov=np.full((3, 3), np.nan).tolist())
    assert all(math.isnan(ds.rdiff_at(bad, freq)[1]) for freq in ds.SCALES.values()) and math.isnan(ds.fit_D_at(bad)[1])
    REPORT.append(f'errors: order-statistic median error / scatter of medians {ratio_med:.2f} (exponential, n 300); formal '
                  f'error / scatter over 300 fits: D(1 km) {kD:.2f}, ln r_diff at 23, 46, 60 and 73 MHz '
                  f'{", ".join(f"{kR[q]:.2f}" for q in sorted(ds.SCALES, key=ds.SCALES.get))}; propagating one parameter at a '
                  f'time would give D(1 km) {np.median(sep) / np.std(lnD):.1f} times the scatter')


def test_the_measurement_gate():
    """No measurement, with the reason, when a fitted parameter sits at a bound of the fit, a jackknife error is undefined or
    zero, or a headline value is not finite (review 2026-12-08: LST 03h above 40 MHz had beta at its bound 4.0 with jackknife
    error 0.000 and was admitted).  A 'no measurement' hour has no value in the night table."""
    r = np.sqrt(ds.bin_edges()[:-1] * ds.bin_edges()[1:])
    steep = ds.fit_power_law(r, (r / 3000.0) ** 5.0 + 1e-4)
    assert any(x.startswith('beta 4 at its upper bound') for x in steep['parameters_at_bound']), steep['parameters_at_bound']
    vals = {'D': 1.0, 'D_err_jackknife': 0.1}
    assert ds.measurement_gate('t', {'parameters_at_bound': [], 'bounds_gated': []}, vals, ['D_err_jackknife']) == []
    # a floor of zero (its lower bound) is listed but is not a failed measurement (the strong screen's fit, which has one)
    assert ds.measurement_gate('t', {'parameters_at_bound': ['noise floor 1e-12 rad^2 at its lower bound'], 'bounds_gated': []},
                               vals, ['D_err_jackknife']) == []
    g = ds.measurement_gate('t', steep, vals, ['D_err_jackknife'])
    assert len(g) == 1 and 'beta 4 at its upper bound' in g[0], g
    g = ds.measurement_gate('t', {}, {'D': float('nan'), 'D_err_jackknife': 0.0}, ['D_err_jackknife'])
    assert len(g) == 2 and 'jackknife error undefined or zero (D_err_jackknife)' in g[0] and 'not finite (D)' in g[1], g
    assert math.isnan(ds._jackknife([1.0, float('nan'), 2.0])) and ds._jackknife([4.0, 4.0, 4.0]) == 0.0
    # in an hour: the joint fit's parameters reported at a bound make the source and the hour 'no measurement'
    h, _ = hour_iso()
    orig = ds.fit_power_law

    def pinned(r_, D_, beta_fixed=None, th=None):
        out = orig(r_, D_, beta_fixed=beta_fixed, th=th)
        if beta_fixed is None and th is None and out.get('ok'):
            out['parameters_at_bound'] = out['bounds_gated'] = ['beta 4 at its upper bound']
        return out
    ds.fit_power_law = pinned
    try:
        rec = h.record()
    finally:
        ds.fit_power_law = orig
    s = _src(rec, 'SynIso')
    assert not s['admitted'] and any('joint fit, all subbands: fitted beta 4 at its upper bound' in x for x in s['reasons'])
    assert rec['status'] == 'lower limit' and rec['headline']['no_value_status'] == rec['status_all_subbands'] == 'no measurement'
    assert 'SynIso' in rec['no_measurement_reasons_all_subbands']
    assert rec['combined_above_40MHz']['status'] == 'no measurement' and 'upper bound' in str(rec['no_measurement_reasons']['SynIso'])
    row = ds.night_row(rec, 'x.json')
    assert (row['status'], row['headline_no_value_status']) == ('lower limit', 'no measurement')
    assert row.get('D1km_60MHz_vertical_rad2') is None and row.get('beta') is None and row['headline_beta'] is None
    assert 'upper bound' in row['reasons_all_subbands'] and 'upper bound' in row['reasons'] and row.get(ds._a40('D1km_60MHz_vertical_rad2')) is None
    REPORT.append('measurement gate: ' + '; '.join(s['reasons']))

def test_recovers_a_strong_screen_with_phase_wraps():
    """r_diff 3 km at 60 MHz: D(1 km) ~ 0.1 rad^2 at 60 MHz, ~1 rad^2 at 18 MHz; the snapshot grid search and the joint fit
    must follow the wrapped low-frequency phases."""
    h = Hour(BANDS_LOW, [dict(name='SynStrong', screen=dict(beta=1.89, r_diff60_m=3e3, speed_mps=170, dir_deg=20, seed=23))],
             seed=4)
    rec = h.record()
    s, _ = check_recovery('strong, r_diff 3 km', rec, h, 'SynStrong')
    assert s['tec_fit']['residual_fraction_above_half_pi'] < 1e-3, s['tec_fit']
    # this noiseless screen's floor fits to zero (the floor's lower bound): listed, and not a failed measurement (the gate)
    assert s['fit_parameters_at_bound'] == ['noise floor 1e-12 rad^2 at its lower bound'] and s['admitted'], s['reasons']


def test_a_realistic_noise_floor_is_fitted_not_absorbed():
    """Thermal noise 0.02 of the gain per Jones element and channel: the binned D(r) minus the fitted floor follows T1 where
    T1 is at least 10 times the floor, D(1 km) holds within 5%, and beta and r_diff within TOL_NOISE (the floor hides the
    short baselines, where T1's local slope is steeper)."""
    h0, _ = hour_iso()
    h = Hour(BANDS_LOW, h0.screens, noise=0.02)
    rec = h.record()
    s, tr = check_recovery('isotropic, realistic noise', rec, h, 'SynIso', tol=TOL_NOISE)
    N = s['noise_floor_60MHz_rad2']
    assert N > 0
    t1 = {round(b['r_lo'], 6): b['D'] for b in tr['bins']}
    n = 0
    for b in s['curve_60MHz']:
        d1 = t1.get(round(b['r_lo'], 6))
        if d1 is not None and d1 >= 10 * N:
            n += 1
            assert abs((b['D'] - N) / d1 - 1) <= TOL_NOISE['curve_rel'], (b, d1, N)
    small = s['curve_60MHz'][0]
    excess = small['D'] - t1[round(small['r_lo'], 6)]
    REPORT.append(f'realistic noise: fitted floor {N:.2e} rad^2 at 60 MHz; the shortest bin ({small["r_med"]:.0f} m) exceeds T1 '
                  f'by {excess:.2e} rad^2; {n} bins checked against T1 within {TOL_NOISE["curve_rel"]:.0%}')
    assert n >= 5 and 0.5 <= N / excess <= 2.0, (n, N, excess)


def test_the_dispersive_admission():
    """A source whose phase scales as nu (non-dispersive) is measured but not admitted (its excess rises as nu^+2); the
    dispersive one is admitted with alpha near -2, and only it enters the combined value."""
    h = Hour(BANDS_HIGH, [dict(name='SynDisp', screen=dict(beta=1.7, r_diff60_m=10e3, seed=31)),
                          dict(name='SynFlat', screen=dict(beta=1.7, r_diff60_m=10e3, seed=32), dispersive=False)], seed=6)
    rec = h.record()
    d, f = _src(rec, 'SynDisp'), _src(rec, 'SynFlat')
    REPORT.append(f'dispersive admission: alpha {d["alpha"]:.3f} (dispersive source, admitted {d["admitted"]}), '
                  f'{f["alpha"]:.3f} (phase proportional to nu, admitted {f["admitted"]}: {f["reasons"]})')
    assert d['admitted'] and abs(d['alpha'] + 2) <= 0.05, d['alpha']
    assert not f['admitted'] and abs(f['alpha'] - 2) <= 0.1 and any('not dispersive' in x for x in f['reasons']), f['reasons']
    assert rec['combined']['sources'] == ['SynDisp'] and rec['status'] == 'measured'
    assert abs(rec['combined']['D1km_60MHz_vertical_rad2'] / d['D1km_60MHz_vertical_rad2'] - 1) < 1e-12
    for e in d['subbands']:                  # each subband's own D(1 km), scaled to 60 MHz, agrees with the joint value
        assert abs(e['D1km_scaled_60MHz_rad2'] / d['D1km_60MHz_slant_rad2'] - 1) < 0.1, (e['band'], e['D1km_scaled_60MHz_rad2'])


def test_solved_fraction_missing_subband_and_no_measurement():
    """Solved in fewer than 90% of the snapshots of one subband, or absent from one subband: not admitted, with the reason;
    an hour with no admitted source records 'no measurement' with every source's reasons."""
    h = Hour(BANDS_HIGH, [dict(name='SynGappy', screen=dict(beta=1.7, r_diff60_m=10e3, seed=41)),
                          dict(name='SynMissing', screen=dict(beta=1.7, r_diff60_m=10e3, seed=42))], seed=7)
    gap = np.arange(100, 100 + int(0.12 * N_SNAP))
    rec = h.record(drop={'69MHz': ['SynMissing']}, extra_unsolved={'59MHz': {'SynGappy': gap}})
    g, m = _src(rec, 'SynGappy'), _src(rec, 'SynMissing')
    assert not g['admitted'] and g['solved_fraction_by_subband']['59MHz'] < ds.MIN_SOLVED_FRACTION
    assert any('59MHz' in x and 'solved in fewer' in x for x in g['reasons']), g['reasons']
    assert not m['admitted'] and m['solved_fraction_by_subband']['69MHz'] == 0.0
    assert any('69MHz' in x for x in m['reasons']), m['reasons']
    assert rec['status_all_subbands'] == 'no measurement' and set(rec['no_measurement_reasons_all_subbands']) == {'SynGappy', 'SynMissing'}
    # the hour's own status: a subband that is solved too seldom, or lacks the source, is a data problem and is named for that
    assert (rec['status'], rec['headline']['no_value_status']) == ('lower limit', 'no measurement: data problem'), rec['status_text']
    assert rec['headline']['data_problem_subbands'] == {'SynGappy': ['59MHz'], 'SynMissing': ['69MHz']}
    assert rec['status_text'].startswith('lower limit: r_diff(60 MHz) at least ') and rec['status_text'].endswith(
        '; no measurement: data problem (failing: SynGappy: 59MHz; SynMissing: 69MHz)'), rec['status_text']
    for x, b in ((g, '59MHz'), (m, '69MHz')):
        c = x['censored_above_40MHz']
        assert c['case'] == ds.DATA_PROBLEM and c['subbands_not_solved'] == [b] and c['subbands_below_floor'] == c['subbands_not_measured'] == [], c
        assert c['reasons'] == [f'solved in fewer than 90% of the snapshots in {b}'], c['reasons']
    assert 'beta' in g and np.isfinite(g['D1km_60MHz_slant_rad2'])          # measured all the same (a recorded diagnostic)


def test_slant_vertical_frequency_scaling_and_secondary_columns():
    h, rec = hour_iso()
    s = _src(rec, 'SynIso')
    el = np.linspace(55.0, 62.0, N_SNAP)
    keep = np.ones(N_SNAP, bool)
    keep[h.unsolved['SynIso']] = False
    m2 = float(np.mean(ds.slant_factor_sq(el[keep])))
    assert abs(s['slant_factor_sq_mean'] / m2 - 1) < 1e-9
    assert abs(ds.slant_factor_sq(90.0) - 1) < 1e-12
    sinchi = ds.EARTH_RADIUS_M * math.cos(math.radians(30)) / (ds.EARTH_RADIUS_M + ds.LAYER_HEIGHT_M)
    assert abs(ds.slant_factor_sq(30.0) - 1 / (1 - sinchi ** 2)) < 1e-12
    b = s['beta']
    assert abs(s['r_diff_60MHz_vertical_m'] / (s['r_diff_60MHz_slant_m'] * m2 ** (1 / b)) - 1) < 1e-9
    assert abs(s['D1km_60MHz_vertical_rad2'] * m2 / s['D1km_60MHz_slant_rad2'] - 1) < 1e-9
    assert np.isfinite(s['r_diff_60MHz_fixed_beta_vertical_m']) and s['field_angle_deg'] is None
    assert 'IGRF' in s['field_angle_reason']
    assert len(s['tenmin']) == 6 and all(np.isfinite(t['D1km_60MHz_vertical_rad2']) for t in s['tenmin'])
    assert np.isfinite(s['beta_err_jackknife']) and np.isfinite(s['r_diff_60MHz_vertical_err_jackknife_m'])
    assert s['nondispersive_D1km_60MHz_rad2'] is None and 'once per hour' in s['nondispersive_reason']
    c = rec['combined']
    assert abs(c['D1km_60MHz_vertical_rad2'] / s['D1km_60MHz_vertical_rad2'] - 1) < 1e-12
    assert abs(c['beta'] - b) < 0.02, (c['beta'], b)
    # the floor and the fitted baseline range are recorded beside D(1 km) (review 2026-12-08), with D(1 km) - floor
    fl = s['noise_floor_60MHz_rad2']
    assert abs(s['D1km_60MHz_slant_minus_floor_rad2'] - (s['D1km_60MHz_slant_rad2'] - fl)) < 1e-15
    assert abs(s['D1km_60MHz_vertical_minus_floor_rad2'] * m2 - s['D1km_60MHz_slant_minus_floor_rad2']) < 1e-12
    assert abs(s['noise_floor_fraction_of_D1km'] * s['D1km_60MHz_slant_rad2'] - fl) < 1e-15
    bins = [x for x in s['curve_60MHz'] if x['D'] > 0]
    assert 10.0 <= s['fit_r_min_m'] < s['fit_r_max_m'] <= 2400.0 and s['fit_n_bins'] >= 5, (s['fit_r_min_m'], s['fit_r_max_m'])
    assert min(x['r_med'] for x in bins) <= s['fit_r_min_m'] and s['fit_r_max_m'] <= max(x['r_med'] for x in bins)
    assert abs(c['D1km_60MHz_vertical_minus_floor_rad2'] / s['D1km_60MHz_vertical_minus_floor_rad2'] - 1) < 1e-12
    assert np.isfinite(c['fit_r_min_m']) and np.isfinite(c['noise_floor_fraction_of_D1km'])
    present = [sb for sb in s['subbands'] if 'reason' not in sb]
    assert present and all(sb['fit_r_min_m'] < sb['fit_r_max_m'] for sb in present if sb['fit_ok'])
    rows = ds.source_rows(rec)
    assert rows[0]['D1km_60MHz_slant_minus_floor_rad2'] == s['D1km_60MHz_slant_minus_floor_rad2'] and rows[0]['fit_r_max_m']
    nr = ds.night_row(rec, 'x.json')
    assert nr['D1km_60MHz_vertical_minus_floor_rad2'] == c['D1km_60MHz_vertical_minus_floor_rad2'] and nr['fit_r_min_m']
    # review 2026-12-08: the minimum converged fraction, the block-mean-subtracted diagnostic, the nu^-3 flag, the second fit
    assert set(ds.SOURCE_COLUMNS) >= set(rows[0]) and set(ds.NIGHT_COLUMNS) >= set(nr)
    assert rows[0]['converged_fraction_min'] == s['converged_fraction_min'] == min(
        s['converged_fraction_by_subband'].values()), s['converged_fraction_min']
    assert rows[0]['third_order_term'] is False and nr['third_order_term'] is False
    assert 0 < s['D1km_60MHz_slant_blockmean_subtracted_rad2'] < s['D1km_60MHz_slant_rad2']
    assert rows[0]['D1km_60MHz_slant_blockmean_subtracted_rad2'] == s['D1km_60MHz_slant_blockmean_subtracted_rad2']
    assert nr['D1km_60MHz_vertical_blockmean_subtracted_rad2'] == c['D1km_60MHz_vertical_blockmean_subtracted_rad2'] > 0
    a40 = rec['combined_above_40MHz']
    assert nr['status_above40MHz'] == a40['status'] == 'measured'
    assert nr['sources_admitted_above40MHz'] == a40['sources'] and nr['n_sources_admitted_above40MHz'] == a40['n_sources'] >= 1
    assert nr[ds._a40('D1km_60MHz_vertical_rad2')] == a40['D1km_60MHz_vertical_rad2'] and nr[ds._a40('beta')] == a40['beta']
    assert rows[0][ds._a40('D1km_60MHz_slant_rad2')] == s['above_40MHz']['D1km_60MHz_slant_rad2']
    REPORT.append(f'one hour (isotropic screen): combined vertical D(1 km, 60 MHz) {c["D1km_60MHz_vertical_rad2"]:.3e} rad^2 '
                  f'(formal {c["D1km_60MHz_vertical_err_formal_rad2"]:.1e}, jackknife {c["D1km_60MHz_vertical_err_jackknife_rad2"]:.1e}), '
                  f'r_diff {c["r_diff_60MHz_m"] / 1e3:.2f} km at 60 MHz (jackknife {c["r_diff_60MHz_err_jackknife_m"] / 1e3:.2f} km), '
                  + ', '.join(f'{c[q + "_m"] / 1e3:.2f} km at {f / 1e6:.0f} MHz' for q, f in ds.QUOTED_SCALES.items()) + f', beta {c["beta"]:.3f}; fixed beta 1.89: '
                  f'{c["r_diff_60MHz_fixed_beta_m"] / 1e3:.2f} km')


def _grows_as_the_power_law(d, beta, form):
    """Whether the scales ``form`` (a key with {} for r_diff_<f>MHz) of ``d`` follow r(f) = r(60 MHz) x (f / 60 MHz)^(2 / beta)."""
    r60 = d[form.format('r_diff_60MHz')]
    return r60 > 0 and all(abs(d[form.format(f'r_diff_{f:.0f}MHz')] / (r60 * (f / 60) ** (2 / beta)) - 1) < 1e-9 for f in (23, 46, 73))


def test_the_scale_is_quoted_at_frequencies_of_the_band():
    """Gregg 2026-12-27: the diffractive scale at 23, 46 and 73 MHz, no longer at 150 MHz.  Every place that holds r_diff at 60 MHz -
    of a source, of the combination, of the second fit, of the refits, of the 6-hour window, slant and vertical, with the slope fitted or
    held, a value or a limit - holds it at the three frequencies too, by the fitted power law, each with the same errors; and the record
    and the tables say that a value at a frequency outside the subbands used is carried outside the band of its fit."""
    assert ds.QUOTED_FREQS_HZ == (23.0e6, 46.0e6, 73.0e6) and ds.REFERENCE_FREQ_HZ == 60.0e6
    names = ('r_diff_23MHz', 'r_diff_46MHz', 'r_diff_73MHz')
    assert tuple(ds.QUOTED_SCALES) == names and ds.SCALES == dict(ds.QUOTED_SCALES, r_diff_60MHz=60.0e6)
    _, rec = hour_iso()
    s, c = _src(rec, 'SynIso'), rec['combined']
    for d in (s, s['above_40MHz']):
        assert _grows_as_the_power_law(d, d['beta'], '{}_slant_m') and _grows_as_the_power_law(d, d['beta'], '{}_vertical_m'), d['beta']
    for d in (c, rec['combined_above_40MHz'], rec['headline']):
        assert _grows_as_the_power_law(d, d['beta'], '{}_m'), d['beta']
    assert _grows_as_the_power_law(s, ds.FIXED_BETA, '{}_fixed_beta_vertical_m') and _grows_as_the_power_law(c, ds.FIXED_BETA, '{}_fixed_beta_m')
    for k, one in c['jackknife_delete_one'].items():
        assert _grows_as_the_power_law(one, one['beta'], '{}_m'), k
    # the errors are of ln r_diff at each frequency, which holds the error of the slope with another weight: four different ones
    for kind in ('formal', 'jackknife', 'widened_jackknife'):
        rel = [c[f'{q}_err_{kind}_m'] / c[f'{q}_m'] for q in ds.SCALES]
        assert all(e > 0 for e in rel) and len({f'{e:.6f}' for e in rel}) == 4, (kind, rel)
    # of one source: (relative formal error)^2 is a parabola in ln(f^2 m2) (rdiff_at), with the squared slant factor m2 = 1 for the slant
    # scale, so the errors of the vertical scale at the four frequencies follow from those of the slant one
    ln_f2 = 2 * np.log([f / 60.0e6 for f in ds.SCALES.values()])
    for d in (s, s['above_40MHz']):
        slant, vertical = ([(d[f'{q}_{to}_err_formal_m'] / d[f'{q}_{to}_m']) ** 2 for q in ds.SCALES] for to in ('slant', 'vertical'))
        ln_m2 = d['beta'] * math.log(d['r_diff_60MHz_vertical_m'] / d['r_diff_60MHz_slant_m'])
        want = np.polyval(np.polyfit(ln_f2, slant, 2), ln_f2 + ln_m2)
        assert ln_m2 > 0.05 and np.allclose(vertical, want, rtol=1e-6, atol=0), ('formal error of the vertical scale', vertical, want)
        for kind in ('jackknife', 'widened_jackknife'):
            rel = [d[f'{q}_vertical_err_{kind}_m'] / d[f'{q}_vertical_m'] for q in ds.SCALES]
            assert all(e > 0 for e in rel) and len({f'{e:.6f}' for e in rel}) == 4, ('vertical', kind, rel)
    # a limit: r_diff grows as f^(2 / LIMIT_SLOPE), and is empty where the bound on D(1 km) at that frequency exceeds 1 rad^2
    h, red, recs = quiet_hour()
    limits = [x['limit_above_40MHz'] for x in recs['SynQuiet', 'SynScattered', 'SynGood']['sources'] if x['limit_above_40MHz'].get('subband')]
    assert len(limits) == 3 and all(_grows_as_the_power_law(x, ds.LIMIT_SLOPE, '{}_lower_m') for x in limits), limits
    for d1, empty in ((0.146, ()), (0.148, ('r_diff_23MHz',)), (0.587, ('r_diff_23MHz',)), (0.589, ('r_diff_23MHz', 'r_diff_46MHz'))):
        assert tuple(q for q in names if ds._limit_scales(d1)[f'{q}_lower_m'] is None) == empty, d1
    # every key and column of 60 MHz has its three companions, and none of 150 MHz is left
    w = ds.analyze_window(night_six().inputs)
    assert _grows_as_the_power_law(w['combined'], w['combined']['beta'], '{}_m'), w['combined']['beta']

    def keys(x):
        return set().union(*(({str(k)} | keys(v)) for k, v in x.items())) if isinstance(x, dict) else (
            set().union(set(), *map(keys, x)) if isinstance(x, (list, tuple)) else set())
    # (the slant value with the slope held is of 60 MHz alone, and the tables hold the slant values and the values with the slope held at
    # 60 MHz alone)
    record_60, table_60 = ('r_diff_60MHz_fixed_beta_slant',), ('r_diff_60MHz_slant', 'r_diff_60MHz_fixed_beta')
    for what, have, only_60 in (('hour', keys(rec), record_60), ('quiet hour', keys(recs['SynQuiet', 'SynScattered']), record_60),
                                ('window', keys(w), record_60), ('source table', ds.SOURCE_COLUMNS, table_60), ('night table', ds.NIGHT_COLUMNS, table_60)):
        scales = [k for k in have if 'r_diff_60MHz' in k and not k.startswith(only_60)]
        assert len(scales) >= 6 and not [k for k in have if '150MHz' in k], what
        assert not [k.replace('r_diff_60MHz', q) for k in scales for q in names if k.replace('r_diff_60MHz', q) not in have], what
    said = rec['scale_definition']
    assert said == ds.SCALE_DEFINITION and '23.0, 46.0, 60.0, 73.0 MHz' in said, said
    assert 'At any f outside the subbands that a value or a limit comes from (the record lists them), it is carried outside the band it was fitted in' in said, said
    assert '23 MHz always is outside in the fits above 40 MHz' in said and '73 MHz is where the subbands used end below it' in said, said
    # which frequencies a record of this version, or of the one before, has: from its own settings
    assert ds.scales_of(rec['settings']) == ds.SCALES and ds.HEADLINE_VALUES == ds.headline_values(ds.scales_of(rec['settings']))
    old = ds.scales_of({'REFERENCE_FREQ_HZ': 60.0e6, 'COMPARISON_FREQ_HZ': 150.0e6})
    assert old == {'r_diff_60MHz': 60.0e6, 'r_diff_150MHz': 150.0e6} and 'r_diff_150MHz_err_widened_jackknife_m' in ds.headline_values(old)
    assert 'COMPARISON_FREQ_HZ' not in rec['settings'] and 'QUOTED_FREQS_HZ' not in ds._settings(), 'a reduction does not depend on them'


def test_the_second_fit_has_its_own_admission():
    """The fit over the subbands at or above 40 MHz is admitted on ITS subbands (solved fraction and the dispersive check):
    a source that fails only in a subband below 40 MHz is not admitted in the primary fit and is admitted in the second
    one; a failure in a subband above 40 MHz refuses both."""
    h = Hour(BANDS_LOW, [dict(name='SynLow', screen=dict(beta=1.7, r_diff60_m=10e3, seed=43))], seed=8)
    gap = np.arange(100, 100 + int(0.12 * N_SNAP))
    rec = h.record(extra_unsolved={'18MHz': {'SynLow': gap}})
    s = _src(rec, 'SynLow')
    a = s['above_40MHz']
    assert not s['admitted'] and any('18MHz' in x and 'solved in fewer' in x for x in s['reasons']), s['reasons']
    assert a['admitted'] and a['reasons'] == [] and a['subbands'] == ['46MHz', '55MHz', '64MHz', '73MHz', '82MHz'], a['reasons']
    assert abs(a['alpha'] + 2) <= 0.1 and np.isfinite(a['D1km_60MHz_slant_rad2']), a['alpha']
    assert rec['status_all_subbands'] == 'no measurement' and rec['status'] == rec['combined_above_40MHz']['status'] == 'measured'
    nr = ds.night_row(rec, 'x.json')
    assert not nr.get('D1km_60MHz_vertical_rad2') and nr[ds._a40('D1km_60MHz_vertical_rad2')] > 0
    # the night table lists each fit's own sources: they differ here
    assert nr['sources_admitted'] == [] and nr['n_sources_admitted'] == 0
    assert nr['sources_admitted_above40MHz'] == ['SynLow'] and nr['n_sources_admitted_above40MHz'] == 1
    nr2 = ds.night_row(h.record(extra_unsolved={'64MHz': {'SynLow': gap}}), 'x.json')
    assert nr2['sources_admitted_above40MHz'] == [] and nr2['n_sources_admitted_above40MHz'] == 0
    rec2 = h.record(extra_unsolved={'64MHz': {'SynLow': gap}})
    s2 = _src(rec2, 'SynLow')
    assert not s2['admitted'] and not s2['above_40MHz']['admitted']
    assert any('64MHz' in x and 'solved in fewer' in x for x in s2['above_40MHz']['reasons']), s2['above_40MHz']['reasons']
    REPORT.append(f'second fit (subbands at or above 40 MHz): a source solved in 88% of the snapshots at 18 MHz is not admitted '
                  f'in the primary fit and is admitted in the second one (alpha {a["alpha"]:.2f} over its 5 subbands); the '
                  f'same gap at 64 MHz refuses both')


def test_the_second_fit_is_tried_whatever_the_all_subband_fit_gives():
    """review 2026-12-09.  (1) The structure-function fit of the all-subband series fails - it is MADE to fail here: for that
    one series ds.fit_power_law answers as it does for a fit that did not converge, and everything else is the step's own.
    The second fit, over the subbands at or above 40 MHz, is tried all the same on its own admission and gives, bit for
    bit, what it gives when the all-subband fit succeeds: the hour is 'no measurement' in the first fit and 'measured' in
    the second.  (2) Each fit's reasons for a missing value are its own: a source held by two subbands below 40 MHz only,
    and a source never solved, have the second fit's reasons in its entry and in the hour's second-fit reasons, not the
    all-subband fit's."""
    h = Hour(BANDS_LOW, [dict(name='SynLow', screen=dict(beta=1.7, r_diff60_m=10e3, seed=44))], seed=9)
    red = [h.reduced(b, h.arrays(b)) for b in h.bands]
    ref = ds.analyze_hour(red)
    real_jv, real_fit = ds._joint_values, ds.fit_power_law

    def all_subband_fit_fails(dT, vT, use, r, block, m2, label, delete_one, widen=True):
        if label != 'joint fit, all subbands':
            return real_jv(dT, vT, use, r, block, m2, label, delete_one, widen)
        ds.fit_power_law = lambda *a, **k: {'ok': False, 'reason': 'made to fail by the test'}
        try:
            return real_jv(dT, vT, use, r, block, m2, label, delete_one, widen)
        finally:
            ds.fit_power_law = real_fit
    ds._joint_values = all_subband_fit_fails
    try:
        rec = ds.analyze_hour(red)
    finally:
        ds._joint_values = real_jv
    s0, s = _src(ref, 'SynLow'), _src(rec, 'SynLow')
    assert s0['admitted'] and s0['above_40MHz']['admitted'] and ref['status'] == 'measured'

    def text(d):
        return json.dumps(d, sort_keys=True, default=ds._json_default)
    why = ['joint fit, all subbands: structure-function fit failed: made to fail by the test']
    assert not s['admitted'] and s['reasons'] == why and 'beta' not in s and 'D1km_60MHz_vertical_rad2' not in s, s['reasons']
    a = s['above_40MHz']
    assert a['admitted'] and a['reasons'] == [] and a['subbands'] == ['46MHz', '55MHz', '64MHz', '73MHz', '82MHz'], a['reasons']
    assert text(a) == text(s0['above_40MHz'])                       # the second fit does not depend on the first one's outcome
    assert rec['status_all_subbands'] == 'no measurement' and rec['no_measurement_reasons_all_subbands'] == {'SynLow': why}
    assert rec['status'] == 'measured' and 'no_measurement_reasons' not in rec
    c = rec['combined_above_40MHz']
    assert c['status'] == 'measured' and c['sources'] == ['SynLow'] and text(c) == text(ref['combined_above_40MHz'])
    nr, row = ds.night_row(rec, 'x.json'), ds.source_rows(rec)[0]
    assert nr['status_all_subbands'] == 'no measurement' and not nr.get('D1km_60MHz_vertical_rad2') and nr['n_sources_admitted'] == 0
    assert nr['status'] == nr['status_above40MHz'] == 'measured' and nr['sources_admitted_above40MHz'] == ['SynLow']
    assert nr[ds._a40('D1km_60MHz_vertical_rad2')] == c['D1km_60MHz_vertical_rad2'] > 0 and nr[ds._a40('beta')] == c['beta']
    assert row['admitted'] is False and row['beta'] is None and row['reasons'] == why
    assert row[ds._a40('admitted')] is True and row[ds._a40('beta')] == a['beta'] and row[ds._a40('reasons')] == []
    # (2) each fit's own reasons
    h2 = Hour(BANDS_LOW, [dict(name='SynBelow', screen=dict(beta=1.7, r_diff60_m=10e3, seed=45)),
                          dict(name='SynNever', screen=dict(beta=1.7, r_diff60_m=10e3, seed=46))], seed=10)
    rec2 = h2.record(drop={b: ['SynBelow'] for b in BANDS_LOW[2:]},
                     extra_unsolved={b: {'SynNever': np.arange(N_SNAP)} for b in BANDS_LOW})
    lo, nv = _src(rec2, 'SynBelow'), _src(rec2, 'SynNever')
    assert lo['reasons'][-1] == '2 subbands: too few for the joint fit' and nv['reasons'] == ['never solved in this hour']
    assert lo['above_40MHz']['subbands'] == [] and not lo['above_40MHz']['admitted'] and not nv['above_40MHz']['admitted']
    assert lo['above_40MHz']['reasons'][-1] == '0 subbands at or above 40 MHz: too few for the joint fit', lo['above_40MHz']
    assert any('solved in fewer' in x and '46MHz' in x and '18MHz' not in x for x in lo['above_40MHz']['reasons'])
    assert nv['above_40MHz']['reasons'] == ['never solved in this hour in a subband at or above 40 MHz']
    c2 = rec2['combined_above_40MHz']
    assert rec2['status'] == rec2['status_all_subbands'] == 'no measurement' and c2['status'] == 'no measurement'
    assert c2['no_measurement_reasons'] == {'SynBelow': lo['above_40MHz']['reasons'], 'SynNever': nv['above_40MHz']['reasons']}
    assert rec2['no_measurement_reasons_all_subbands'] == {'SynBelow': lo['reasons'], 'SynNever': nv['reasons']}
    # neither source is solved in any subband above 40 MHz: no data problem, and the hour's reasons are those of that fit
    assert rec2['headline']['data_problem_subbands'] == {} and rec2['status_text'] == (
        'no measurement; no lower limit: no source solved above 40 MHz at a mean elevation of 30 deg or higher'), rec2['status_text']
    assert lo['censored_above_40MHz']['case'] == nv['censored_above_40MHz']['case'] == ds.NOT_SOLVED == 'solved in too few snapshots'
    assert set(lo['censored_above_40MHz']) == set(nv['censored_above_40MHz'])
    assert lo['censored_above_40MHz']['subbands_not_solved'] == nv['censored_above_40MHz']['subbands_not_solved'] == BANDS_LOW[3:]
    # (without that fit's sentence on the floor, which would call the unsolved subbands "not positive (or not measured)")
    assert 'not positive' in lo['above_40MHz']['reasons'][1] and rec2['no_measurement_reasons'] == {
        'SynBelow': [lo['above_40MHz']['reasons'][0], lo['above_40MHz']['reasons'][2]], 'SynNever': nv['above_40MHz']['reasons']}
    assert not any('2 subbands: too few' in x for x in c2['no_measurement_reasons']['SynBelow'])
    rows2 = {r['source']: r for r in ds.source_rows(rec2)}
    assert rows2['SynBelow'][ds._a40('admitted')] is False and rows2['SynNever'][ds._a40('reasons')] == nv['above_40MHz']['reasons']
    assert json.loads(ds.night_row(rec2, 'x.json')['reasons_above40MHz']) == c2['no_measurement_reasons']
    REPORT.append(f'second fit tried whatever the all-subband fit gives: with that fit made to fail, the fit over 46-82 MHz is '
                  f'admitted and equal, bit for bit, to the one beside a successful all-subband fit (D(1 km) vertical '
                  f'{c["D1km_60MHz_vertical_rad2"]:.3e} rad^2, beta {c["beta"]:.3f}); a source in 18 and 27 MHz only and a '
                  f'source never solved carry the second fit\'s own reasons ({lo["above_40MHz"]["reasons"][-1]!r}; '
                  f'{nv["above_40MHz"]["reasons"][0]!r})')


def test_the_source_table_has_the_errors_of_the_vertical_D_and_the_record_what_the_calibration_covers():
    """review 2026-12-09.  The source table carries the three errors of the vertical D(1 km) - formal, raw jackknife, widened
    jackknife - for both fits, as the record holds them: since each delete-one value is divided by the slant factor of ITS
    remaining snapshots they do not follow from the slant errors.  The record says what the widening factors' calibration
    covers: one source at the zenith in the first fit; the combined values and the second fit use the same factors without
    their own calibration."""
    h, rec = hour_iso()
    s, row = _src(rec, 'SynIso'), ds.source_rows(rec)[0]
    keys = ['D1km_60MHz_vertical_err_formal_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2',
            'D1km_60MHz_vertical_err_widened_jackknife_rad2']
    for k in keys:                                               # the first fit's three (missing from the table before)
        assert k in ds.SOURCE_COLUMNS, k
    for k in ['D1km_60MHz_vertical_rad2'] + keys:                # and the second fit's value with its three
        assert ds._a40(k) in ds.SOURCE_COLUMNS, k
        assert row[k] == s[k] > 0 and row[ds._a40(k)] == s['above_40MHz'][k] > 0, k
    assert len(ds.SOURCE_COLUMNS) == len(set(ds.SOURCE_COLUMNS))
    head = ds._csv_text(ds.SOURCE_COLUMNS, [row], {'product': 'test'}).splitlines()[1].split(',')
    assert head == ds.SOURCE_COLUMNS, head
    m2 = s['slant_factor_sq_mean']
    from_slant = s['D1km_60MHz_slant_err_jackknife_rad2'] / m2
    rel = s['D1km_60MHz_vertical_err_jackknife_rad2'] / from_slant - 1
    assert abs(rel) > 1e-6, rel                                      # not the slant error over the hour's slant factor
    assert abs(s['D1km_60MHz_vertical_err_widened_jackknife_rad2']
               / (ds.JACKKNIFE_WIDENING_D1KM * s['D1km_60MHz_vertical_err_jackknife_rad2']) - 1) < 1e-12
    jw = rec['jackknife_widening']
    assert jw['calibration_covers'] == ds.JACKKNIFE_CALIBRATION_COVERS
    assert 'ONE source at the zenith in the first fit' in jw['calibration_covers']
    assert 'use the same factors without their own calibration' in jw['calibration_covers']
    assert 'in both fits' not in jw['applies_to'] and 'second fit' in jw['applies_to'], jw['applies_to']
    with open(os.path.join(ROOT, ds.JACKKNIFE_CALIBRATION['file']), encoding='utf-8') as f:
        cal = json.load(f)
    assert 'the source at the zenith' in cal['level'] and 'TEC series' in cal['level'], cal['level']
    REPORT.append(f'source table: the vertical D(1 km) with its formal, raw-jackknife and widened errors for both fits '
                  f'({len(ds.SOURCE_COLUMNS)} columns); its raw jackknife differs from the slant one over the hour\'s slant '
                  f'factor by {rel:+.2%} (elevation 55-62 deg); the record says the calibration covers one source at the zenith '
                  f'in the first fit')


def test_the_widened_jackknife_and_its_calibration():
    """D(1 km), beta and r_diff (60, 23, 46 and 73 MHz) of an hour carry their raw 10-minute-block jackknife times their own
    constant (JACKKNIFE_WIDENING_...) in their own columns, the raw jackknife and the formal error beside them; the
    constants are the calibration file's factors, and the record names the calibration with the file's checksum.  What the
    factors do not cover is in the file too: against the noise-free fit the widened error of beta covers too rarely."""
    import hashlib
    with open(os.path.join(ROOT, ds.JACKKNIFE_CALIBRATION['file']), 'rb') as f:
        raw = f.read()
    cal = json.loads(raw)
    F = ds.JACKKNIFE_WIDENING
    assert F == {'D1km_60MHz': ds.JACKKNIFE_WIDENING_D1KM, 'beta': ds.JACKKNIFE_WIDENING_BETA,
                 'r_diff_60MHz': ds.JACKKNIFE_WIDENING_RDIFF_60MHZ, **dict(zip(ds.QUOTED_SCALES, ds.JACKKNIFE_WIDENING_RDIFF_QUOTED))}
    assert len(F) == 6 and len(ds.JACKKNIFE_WIDENING_RDIFF_QUOTED) == 3
    assert hashlib.sha256(raw).hexdigest() == ds.JACKKNIFE_CALIBRATION['sha256']
    assert cal['calibration'] == ds.JACKKNIFE_CALIBRATION['id'] and cal['factors'] == F
    g = cal['grid']
    assert (min(g['outer_scale_m']), max(g['outer_scale_m'])) == (100.0e3, 10000.0e3)
    assert (min(g['speed_mps']), max(g['speed_mps'])) == (100.0, 200.0) and g['ten_minute_blocks'] == 6
    spread = {}
    for name, f in F.items():
        q = cal['quantities'][name]
        assert q['factor'] == f == round(q['factor_unrounded'], 2), name
        assert q['hours_measured'] >= 10000 and abs(q['coverage_with_factor'] - cal['coverage_target']) < 0.01, name
        assert q['coverage_raw_jackknife'] < cal['coverage_target'] - 0.02, name       # the raw jackknife is too small
        # how much the factor needed changes with the conditions: one at a time, and by slope with outer scale
        by = {k: {v: e['factor'] for v, e in m.items()} for k, m in q['by'].items()}
        two = q['by_beta_and_outer_scale']
        assert len(two) == 10 and all(e['measured'] >= 1000 for e in two.values()), name
        cov = [e['coverage_with_factor'] for e in two.values()]
        spread[name] = (max(abs(x - f) for m in by.values() for x in m.values()), min(cov), max(cov))
        assert spread[name][0] <= 0.15 and abs(spread[name][1] - 0.6827) <= 0.1 and abs(spread[name][2] - 0.6827) <= 0.1, spread
    assert spread['D1km_60MHz'][0] <= 0.1, spread
    # what the factors do not cover: the fitted slope moves down with the noise floor, so against the fit WITHOUT the
    # floor the estimate is low and the widened error covers in well under 68% of the hours (the PR's known limit)
    nf = cal['quantities']['beta']['against_noise_free_fit']
    assert nf['pooled']['error_median'] < -0.01 and nf['pooled']['coverage_with_factor'] < cal['coverage_target'] - 0.05, nf['pooled']
    assert all('against_noise_free_fit' in cal['quantities'][q] for q in ds.SCALES)
    assert 'against_noise_free_fit' not in cal['quantities']['D1km_60MHz']            # interpolated, not fitted
    # the whole step (Jones matrices, the reduction, the joint fit) against the TEC level of the calibration: D(1 km) and
    # its jackknife agree with the realistic instrument
    ws = cal['whole_step_check']
    assert len(ws) >= 4 and all(e['compared'] >= 0.9 * e['hours'] >= 20 for e in ws), [(e['hours'], e['compared']) for e in ws]
    for e in ws:
        assert set(e['quantities']) == set(F)
        if e['delay_drift_ns'] <= DELAY_DRIFT_NS and e['noise'] <= 0.02:
            assert abs(e['D_full_over_tec_median'] - 1) < 0.01 and abs(e['jackknife_full_over_tec_median'] - 1) < 0.03, e
    # the calibration is of the jackknife whose delete-one values are of the remaining data (JACKKNIFE_RULE).  Its hours
    # stand at the zenith (slant factor 1 for every delete-one sample); the whole-step hours, whose source climbs from 55
    # to 62 deg, give the step's vertical jackknife (delete-one slant factors) over its slant jackknife
    assert cal['delete_one_values'] == ds.JACKKNIFE_RULE and 'zenith' in cal['level']
    vos = [e['vertical_over_slant_jackknife'] for e in ws]
    assert all(set(v) == {'D1km_60MHz', *ds.SCALES} and all(0.9 < v[q][0] < 1.1 for q in v) for v in vos), vos
    REPORT.append('widened jackknife, whole-step hours (source climbing 55-62 deg; these test screens do not follow the slant '
                  'factor): the vertical jackknife over the slant jackknife, median per condition: D(1 km) '
                  + ', '.join(f'{"D(1 km)" if q == "D1km_60MHz" else q} {min(v[q][0] for v in vos):.3f}-{max(v[q][0] for v in vos):.3f}'
                              for q in ('D1km_60MHz', *ds.SCALES)))
    h, rec = hour_iso()
    s, c = _src(rec, 'SynIso'), rec['combined']
    n = 0
    for d in (s, c, s['above_40MHz'], rec['combined_above_40MHz']):
        for k in [k for k in d if '_err_jackknife' in k]:
            f = F[next(q for q in F if k.startswith(q + '_'))]
            assert d[k] > 0 and abs(d[k.replace('_err_jackknife', '_err_widened_jackknife')] / (f * d[k]) - 1) < 1e-12, k
            assert d[k.replace('_err_jackknife', '_err_formal')] > 0, k
            n += 1
    assert n == 7 + 6 + 7 + 6, n      # per source: D slant and vertical, beta, r_diff at four frequencies; combined: six
    assert s['jackknife_blocks'] == c['jackknife_blocks'] == 6
    jw = rec['jackknife_widening']
    assert jw['factors'] == F and jw['calibration'] == ds.JACKKNIFE_CALIBRATION and 'not_covered' in jw
    assert rec['settings']['JACKKNIFE_CALIBRATION'] == ds.JACKKNIFE_CALIBRATION
    assert [rec['settings'][k] for k in ('JACKKNIFE_WIDENING_D1KM', 'JACKKNIFE_WIDENING_BETA', 'JACKKNIFE_WIDENING_RDIFF_60MHZ')] + list(
        rec['settings']['JACKKNIFE_WIDENING_RDIFF_QUOTED']) == list(F.values())
    nr, row = ds.night_row(rec, 'x.json'), ds.source_rows(rec)[0]
    for k in ('D1km_60MHz_vertical_err_widened_jackknife_rad2', 'D1km_60MHz_vertical_err_jackknife_rad2', 'beta_err_jackknife',
              'beta_err_widened_jackknife', *(f'{q}_err_{kind}_m' for q in ds.SCALES for kind in ('jackknife', 'widened_jackknife'))):
        assert nr[k] == c[k] and nr[ds._a40(k)] == rec['combined_above_40MHz'][k], k
    assert {k: nr['jackknife_widening_factor_' + k] for k in F} == F
    assert ds.JACKKNIFE_CALIBRATION['sha256'] in nr['jackknife_calibration'] and nr['jackknife_blocks'] == 6
    for k in ('D1km_60MHz_slant_err_widened_jackknife_rad2', 'beta_err_widened_jackknife',
              *(f'{q}_vertical_err_widened_jackknife_m' for q in ds.SCALES)):
        assert row[k] == s[k] and row[ds._a40(k)] == s['above_40MHz'][k], k
    assert set(ds.SOURCE_COLUMNS) >= set(row) and set(ds.NIGHT_COLUMNS) >= set(nr)
    for name, f in F.items():
        q = cal['quantities'][name]
        two = q['by_beta_and_outer_scale']
        line = (f'widened jackknife, {name}: factor {f} = the 68.27th percentile of |estimate - true| / raw jackknife over '
                f'{q["hours_measured"]} synthetic hours ({cal["conditions_count"]} conditions; coverage of the raw jackknife '
                f'{q["coverage_raw_jackknife"]:.3f}, with the factor {q["coverage_with_factor"]:.3f}); by slope and outer scale '
                f'the factor needed is {min(e["factor"] for e in two.values()):.2f}-{max(e["factor"] for e in two.values()):.2f} '
                f'and the coverage with the constant {spread[name][1]:.3f}-{spread[name][2]:.3f}; by single condition '
                f'(160 hours each) the factor needed is {q["by_condition_factor_min_max"][0]:.2f}-'
                f'{q["by_condition_factor_min_max"][1]:.2f}')
        if 'against_noise_free_fit' in q:
            a = q['against_noise_free_fit']
            cv = [e['coverage_with_factor'] for e in a['by_beta_and_outer_scale'].values()]
            line += (f'; AGAINST THE NOISE-FREE FIT: median error {a["pooled"]["error_median"]:+.3f}, coverage with the factor '
                     f'{a["pooled"]["coverage_with_factor"]:.3f} ({min(cv):.3f}-{max(cv):.3f} by slope and outer scale)')
        REPORT.append(line)


def test_the_censored_refit_calibration():
    """The fewest subbands of a censored hour's refit is the calibration file's answer to its criterion as first written, and the record
    names the file with its checksum and says what was found.  What the refit does not deliver is in the file too: D(1 km)
    includes the noise at 1 km, which is a large share of it with few subbands."""
    import hashlib
    with open(os.path.join(ROOT, ds.CENSORED_CALIBRATION['file']), 'rb') as f:
        raw = f.read()
    cal = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == ds.CENSORED_CALIBRATION['sha256']
    assert cal['calibration'] == ds.CENSORED_CALIBRATION['id'] and cal['step_version'].split()[0] == ds.STEP_VERSION.split()[0]
    g, res, lim = cal['grid'], cal['results'], cal['criterion']
    assert (max(g['D1km_over_top_floor']), min(g['D1km_over_top_floor'])) == (3.0, 0.003), g['D1km_over_top_floor']
    assert g['hours'] == 60 * g['conditions'] == 3720 and len(g['floor_over_top_floor_by_subband']) == 10
    # the criterion, worked out again from the numbers in the file: as first written (the step's), and with standard errors
    truth, ref, over = 'against_screen_plus_noise', res['reference'], ({}, {})
    for k, v in res['by_number_of_subbands'].items():
        r = v['reported']
        n, m = r['with_a_value'], ref['with_a_value']
        for j, found in enumerate(over):
            found[k] = [] if n >= lim['hours_with_a_value_at_least'] else ['hours']
            for q in ('D1km_60MHz', 'beta', 'r_diff_60MHz'):
                x, y = r[q][truth], ref[q][truth]['coverage_widened']
                z = x['coverage_widened']
                if abs(x['bias_median']) - j * x['bias_standard_error'] >= lim['bias_over_quoted_error_below'] * r[q]['quoted_error_median']:
                    found[k].append(q + ': bias')
                if y - z > lim['coverage_below_the_reference_by_at_most'] + j * (z * (1 - z) / n + y * (1 - y) / m) ** 0.5:
                    found[k].append(q + ': coverage')
    assert over == (res['limits_exceeded_as_first_written'], res['limits_exceeded_with_standard_errors']) and sorted(over[1]) == list('3456789'), over
    fewest = [min([k for k in range(3, 10) if not any(o[str(i)] for i in range(k, 10))], default=None) for o in over]
    assert fewest == [cal['minimum_subbands'], cal['minimum_with_standard_errors']] and 'standard error' in lim['second_form'], fewest
    h, rec = hour_iso()
    c = rec['censored_refit']
    assert c['minimum_subbands'] == ds.REFIT_MIN_SUBBANDS and c['calibration'] == ds.CENSORED_CALIBRATION
    assert c['found'] == ds.CENSORED_CALIBRATION_FOUND and rec['settings']['CENSORED_CALIBRATION'] == ds.CENSORED_CALIBRATION
    assert ds.REFIT_MIN_SUBBANDS == cal['minimum_subbands']
    # what the record says it found, against the file.  By number of subbands, against the screen plus the fit's own noise:
    found, x = ds.CENSORED_CALIBRATION_FOUND, [res['by_number_of_subbands'][k]['reported']['D1km_60MHz'] for k in '789']
    low = [round(-100 * math.expm1(e[truth]['bias_median']), 1) for e in x]
    cover = [round(100 * e[truth]['coverage_widened']) for e in x]
    assert f'low by {min(low)}-{max(low)}%' in found and f'covers in {min(cover)}-{max(cover)}% of the hours' in found, (low, cover)
    # against the screen alone, apart for the two spreads of the noise over the antennas and by the floor at 82 MHz
    core, flat = (res['by_noise_pattern'][k] for k in ('core noisier', 'uniform'))
    alone = lambda e: e['D1km_60MHz']['against_screen_alone']         # noqa: E731
    high = lambda e: round(100 * math.expm1(alone(e)['bias_median']))  # noqa: E731
    covers = lambda e: round(100 * alone(e)['coverage_widened'])      # noqa: E731
    fc, ff = ([x['refits_by_top_floor_60MHz_rad2'][k] for k in ('0.015', '0.3', '2.5')] for x in (core, flat))
    ten = 'all ten subbands: {}%, {}%'
    for text in ('Core antennas noisier than the outer ones ({} hours): D(1 km) high by {}, {} and {}%'.format(core['refits']['hours'], *map(high, fc)),
                 'the quoted error covers in {}, {} and {}% of the hours ('.format(*map(covers, fc)) + ten.format(high(core['all_ten_subbands']), covers(core['all_ten_subbands'])),
                 'The same noise at every antenna ({} hours): D(1 km) high by {}, {} and {}% ({:.2f}, {:.2f} and {:.2f} in ln)'.format(
                     flat['refits']['hours'], *map(high, ff), *(alone(e)['bias_median'] for e in ff)),
                 'the quoted error covers in {}% ('.format(covers(flat['refits'])) + ten.format(high(flat['all_ten_subbands']), covers(flat['all_ten_subbands'])),
                 'synthetic {:.2f} and {:.2f}'.format(*(x['to_compare_with_real_refits']['ln_median_subband_D1km_over_joint_D1km'] for x in (core, flat))),
                 'the floor is 0.06 of D(1 km) ({:.2f} and {:.2f})'.format(*(x['to_compare_with_real_refits']['floor_over_D1km'] for x in (core, flat))),
                 'a synthetic one {:.2f} and {:.2f}'.format(*(x['to_compare_with_real_refits']['raw_jackknife_error_over_D1km'] for x in (core, flat)))):
        assert text in found, text
    assert [round(e['beta']['against_screen_alone']['bias_median'], 2) for e in fc] == [0.05, 0.05, 0.08] and 'beta high by 0.05-0.08' in found
    assert 'DO NOT CARRY OVER TO REAL HOURS' in found


def test_the_check_of_the_fit_from_the_good_subbands():
    """The fewest good subbands is not smaller than the check file's answer to its criterion for D(1 km) and r_diff, the criterion
    is worked out again here from the numbers in the file, and what the record says it found (GOOD_SUBBANDS_FOUND) is what the
    file holds: also that beta does not meet the criterion, and that subsets without
    the highest subbands do less well than all subsets together."""
    import hashlib
    with open(os.path.join(ROOT, ds.GOOD_SUBBANDS_CHECK['file']), 'rb') as f:
        raw = f.read()
    chk = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == ds.GOOD_SUBBANDS_CHECK['sha256']
    assert chk['check'] == ds.GOOD_SUBBANDS_CHECK['id'] and chk['step_version'].split()[0] == ds.STEP_VERSION.split()[0]
    by, lim, few = chk['by_number_of_subbands'], chk['criterion'], {}
    assert sorted(by) == list('3456789') and (lim['bias_limit'], lim['coverage_limit']) == (0.25, 0.95)
    for q in ('D1km', 'beta', 'r_diff_60MHz'):
        ok = {int(n): abs(o[q]['median_difference']) < 0.25 * o[q]['median_quoted_error'] and o[q]['within_quoted_error'] >= 0.95 for n, o in by.items()}
        few[q] = min((n for n in ok if all(ok[m] for m in ok if m >= n)), default=None)
    assert few == chk['smallest_number_by_criterion'], (few, chk['smallest_number_by_criterion'])
    n = ds.REFIT_MIN_SUBBANDS_NO_OUTER
    assert n == chk['minimum_subbands'] == max(few['D1km'], few['r_diff_60MHz'])
    h, rec = hour_iso()
    assert rec['good_subbands_fit'] == {
        'minimum_subbands': ds.REFIT_MIN_SUBBANDS, 'minimum_subbands_where_outer_antennas_are_missing': n, 'most_bad_subbands': ds.MAX_BAD_SUBBANDS,
        'alpha_test': rec['good_subbands_fit']['alpha_test'], 'check': ds.GOOD_SUBBANDS_CHECK, 'found': ds.GOOD_SUBBANDS_FOUND}
    found, five, w = ds.GOOD_SUBBANDS_FOUND, by[str(n)], 'within_quoted_error'
    top, bottom = (chk['by_kind'][k][str(n)] for k in ('highest', 'lowest'))
    pc = lambda x: round(100 * x)                                         # noqa: E731
    fits = chk['hours_without_a_value']
    few_bands = [x['alpha'] for x in fits if x['good_subbands'] < n]
    # the rules, on every source of these hours: at most two bad subbands, the minimum, and both sides of the alpha test
    for x in fits:
        inside = abs(x['alpha'] - ds.ALPHA_EXPECTED) <= ds.ALPHA_TOLERANCE
        least = n if x['outer_antennas_missing'] else ds.REFIT_MIN_SUBBANDS
        assert not x['admitted'] or (inside and x['bad_subbands'] <= 2 and x['good_subbands'] >= least), x
    both = [x for x in fits if x['admitted'] and x['D1km_60MHz_vertical_from_18_to_32MHz_rad2']]
    ratio = sorted(x['D1km_60MHz_vertical_rad2'] / x['D1km_60MHz_vertical_from_18_to_32MHz_rad2'] for x in both)
    d, r, b = (five[q] for q in ('D1km', 'r_diff_60MHz', 'beta'))
    for text in ('{} good hours of the archive'.format(chk['hours']), '{} subsets of their'.format(chk['subsets']),
                 'the {} subsets of 5 subbands that pass'.format(five['same_sources_admitted']),
                 'D(1 km) within {}% in 95% of them, inside the quoted error in {}%'.format(pc(math.expm1(d['difference_95_percent'])), pc(d[w])),
                 'r_diff(60 MHz) within {}% and inside in {}%'.format(pc(math.expm1(r['difference_95_percent'])), pc(r[w])),
                 'beta within {:.2f}, but inside its quoted error in only {}%'.format(b['difference_95_percent'], pc(b[w])),
                 'D(1 km) is inside in {}% and r_diff in {}%'.format(pc(top['D1km'][w]), pc(top['r_diff_60MHz'][w])),
                 'with the lowest missing r_diff in {}%'.format(pc(bottom['r_diff_60MHz'][w])),
                 'D(1 km) from {} subbands on, by r_diff from {}, by beta only from {}'.format(few['D1km'], few['r_diff_60MHz'], few['beta']),
                 'exponents from {:.1f} to {:+.1f}'.format(min(few_bands), max(few_bands)),
                 '{} sources in {} hours'.format(len(both), len({(x['date'], x['lst']) for x in both})),
                 '{:.2f} to {:.2f} times (median {:.2f})'.format(ratio[0], ratio[-1], np.median(ratio))):
        assert text in found, text


# ---- the headline above 40 MHz, the refit without the highest subbands, the low-band excess (Gregg 2026-12-22; design
# plan/designs/PEEL_QA_IN_V2_DESIGN_20261217.md, sections 3.1, 3.3 and 3.4)
QUIET_BANDS = ['23MHz', '36MHz', '41MHz', '50MHz', '55MHz', '59MHz', '64MHz', '69MHz', '73MHz', '78MHz', '82MHz']
QUIET_LEFT_OUT = ['78MHz', '82MHz']
QUIET_USED = ['41MHz', '50MHz', '55MHz', '59MHz', '64MHz', '69MHz', '73MHz']
SCATTERED = ['59MHz', '82MHz']
FEW_BANDS = ['23MHz', '36MHz', '41MHz', '50MHz', '59MHz', '82MHz']                 # with SCATTERED bad, two good ones above 40 MHz: no value


def _only(reduced, names=None, bands=None):
    """The reduced products cut to some of their sources and subbands: what the same hour gives when the peel had only these."""
    out = []
    for x in reduced:
        if bands is not None and x['band'] not in bands:
            continue
        ix = [x['names'].index(n) for n in names or x['names']]
        S = len(x['names'])
        assert S not in (CH_PER_BAND, N_SNAP, 352)                    # the source axis is told apart by its length
        arr = {k: v[ix] if np.ndim(v) and len(v) == S else v for k, v in x['arrays'].items()}
        out.append(dict(x, arrays=arr, names=[x['names'][i] for i in ix]))
    return out


def quiet_hour():
    """One hour of three sources with known screens, reduced once.  In the subbands named below the antennas of the dense core
    are noisy and the outer ones are not, so that the noise floor (fitted from the short baselines) lies above D(1 km) for
    certain: SynQuiet, a weak screen, there at 78 and 82 MHz only (the highest subbands of a quiet hour); SynScattered, a
    weak screen, at 59 and 82 MHz (not a quiet hour's pattern), and with extra noise at 23 MHz; SynGood, a stronger screen,
    nowhere.  Returns the Hour, its reduced products, the hour records of two sets of sources, and as 'few' the record of
    SynScattered alone in FEW_BANDS, an hour without a value."""
    if 'quiet' not in _CACHE:
        enu = positions()[1]
        core = np.hypot(*(enu[:, :2] - np.median(enu[:, :2], axis=0)).T) < 150.0
        buried = {'SynQuiet': QUIET_LEFT_OUT, 'SynScattered': SCATTERED, 'SynGood': []}

        def noise(name, band):
            if band in buried[name]:
                return np.where(core, 0.3, 0.003)[:, None, None]
            return {'SynGood': 0.02}.get(name, 0.1 if (name, band) == ('SynScattered', '23MHz') else 0.003)
        h = Hour(QUIET_BANDS, [dict(name=n, screen=dict(beta=1.8, r_diff60_m=r, seed=k)) for n, r, k in (
            ('SynQuiet', 25e3, 61), ('SynScattered', 25e3, 62), ('SynGood', 10e3, 63))], seed=12, noise=noise)
        red = [h.reduced(b, h.arrays(b)) for b in h.bands]
        _CACHE['quiet'] = (h, red, {names: ds.analyze_hour(_only(red, names)) for names in (
            ('SynQuiet', 'SynScattered'), ('SynQuiet', 'SynScattered', 'SynGood'))})
        _CACHE['quiet'][2]['few'] = ds.analyze_hour(_only(red, ['SynScattered'], FEW_BANDS))
    return _CACHE['quiet']


def _text(d):
    return json.dumps(d, sort_keys=True, default=ds._json_default)


def _differs(a, b, rel=1e-6, at=''):
    """Where two results differ by more than the rounding of a fit repeated on the same numbers: '' where they do not."""
    a, b = (json.loads(_text(x)) if not at else x for x in (a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return f'{at}: {sorted(set(a) ^ set(b))}' if set(a) != set(b) else next(filter(None, (_differs(a[k], b[k], rel, f'{at}.{k}') for k in a)), '')
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return next(filter(None, (_differs(x, y, rel, f'{at}[{i}]') for i, (x, y) in enumerate(zip(a, b)))), '')
    if isinstance(a, float) and isinstance(b, float):
        return '' if abs(a - b) <= rel * max(abs(a), abs(b)) else f'{at}: {a} {b}'
    return '' if a == b else f'{at}: {a} {b}'


def test_a_quiet_hour_is_refitted_without_its_highest_subbands():
    """Gregg 2026-12-22 (design 3.3).  A source whose D(1 km) lies above the fitted floor up to 73 MHz and below it at 78 and
    82 MHz is refitted from the subbands up to 73 MHz: the refit gives the value of the source's own screen, and is, bit for
    bit, the fit above 40 MHz of the same hour without 78 and 82 MHz.  The hour is 'measured, highest subbands below the
    noise floor', with the subbands used and left out; the fit over all subbands and the fit above 40 MHz stay as they were
    (no measurement).  The hour's other source fails at 59 and 82 MHz: it is a data problem, is not refitted that way, is named,
    and does not enter the value.  Alone, and with two good subbands only, it gives no value."""
    h, red, recs = quiet_hour()
    rec = recs['SynQuiet', 'SynScattered']
    s, bad = _src(rec, 'SynQuiet'), _src(rec, 'SynScattered')
    c = s['censored_above_40MHz']
    assert c['case'] == 'highest subbands below the noise floor' and c['admitted'] and c['reasons'] == [], c
    assert c['subbands'] == c['subbands_above_floor'] == QUIET_USED, c['subbands']
    assert c['subbands_left_out'] == c['subbands_below_floor'] == QUIET_LEFT_OUT and c['subbands_not_measured'] == []
    t = h.truth('SynQuiet')
    ln = {'D': math.log(c['D1km_60MHz_slant_rad2'] / t['D1km']), 'r': math.log(c['r_diff_60MHz_slant_m'] / t['r_diff_60MHz_slant_m'])}
    assert abs(ln['D']) <= TOL['D1km_rel'] and abs(c['beta'] - t['beta']) <= TOL['beta'] and abs(ln['r']) <= TOL['ln_r_diff'], (ln, c['beta'], t['beta'])
    assert abs(c['alpha'] + 2) <= 0.1, c['alpha']
    # the same hour without the two subbands: its fit above 40 MHz is this refit
    cut = _src(ds.analyze_hour(_only(red, ['SynQuiet'], [b for b in QUIET_BANDS if b not in QUIET_LEFT_OUT])), 'SynQuiet')
    assert cut['above_40MHz']['admitted'] and cut['censored_above_40MHz']['case'] == ds.NOT_NEEDED
    assert not cut['censored_above_40MHz']['admitted'] and 'beta' not in cut['censored_above_40MHz']
    assert _text({k: c[k] for k in cut['above_40MHz']}) == _text(cut['above_40MHz'])
    # what existed before stays: both older fits refuse the source for the two subbands
    why = 'D(1 km) minus the floor is not positive (or not measured) in 78MHz, 82MHz'
    assert rec['status_all_subbands'] == rec['combined_above_40MHz']['status'] == 'no measurement'
    assert s['reasons'] == s['above_40MHz']['reasons'] == [why] and rec['no_measurement_reasons_all_subbands']['SynQuiet'] == [why], s['reasons']
    # the headline
    hl = rec['headline']
    assert rec['status'] == hl['status'] == 'measured, highest subbands below the noise floor' and hl['fit'] == ds.HEADLINE_FIT_CENSORED
    assert hl['sources'] == ['SynQuiet'] and hl['subbands'] == {'SynQuiet': QUIET_USED}
    assert hl['subbands_left_out'] == {'SynQuiet': QUIET_LEFT_OUT}
    m2 = s['slant_factor_sq_mean']
    assert m2 > 1.1 and abs(hl['D1km_60MHz_vertical_rad2'] * m2 / c['D1km_60MHz_slant_rad2'] - 1) < 1e-9
    assert all(hl[k] == rec['combined_censored_above_40MHz'][k] for k in ds.HEADLINE_VALUES) and abs(hl['beta'] - c['beta']) < 1e-3
    assert abs(hl['D1km_60MHz_vertical_err_widened_jackknife_rad2'] / hl['D1km_60MHz_vertical_err_jackknife_rad2']
               / ds.JACKKNIFE_WIDENING_D1KM - 1) < 1e-12
    assert 0 < hl['r_diff_23MHz_m'] < hl['r_diff_46MHz_m'] < hl['r_diff_60MHz_m'] < hl['r_diff_73MHz_m'] and hl['jackknife_blocks'] == 6
    assert rec['status_text'] == ds.headline_text(rec) == ('measured, highest subbands below the noise floor (subbands above 40 MHz: '
                                                           'SynQuiet 7, left out 78MHz, 82MHz)'), rec['status_text']
    assert hl['reasons'] == hl['data_problem_subbands'] == {} and 'no_measurement_reasons' not in rec      # there is a value
    # the data problem of the other source
    b = bad['censored_above_40MHz']
    assert b['case'] == 'data problem' and b['subbands'] == [] and not b['admitted'] and 'beta' not in b
    assert b['subbands_below_floor'] == SCATTERED and '59MHz, 82MHz' in b['reasons'][0], b['reasons']
    only = recs['few']
    few = _src(only, 'SynScattered')['censored_above_40MHz']['reasons'] + [f'2 good subbands above 40 MHz: a value is reported from {ds.REFIT_MIN_SUBBANDS} on']
    assert only['status'] == only['headline']['status'] == 'lower limit' and only['headline']['fit'] is None
    assert only['headline']['no_value_status'] == 'no measurement: data problem' and hl['no_value_status'] is hl['lower_limit'] is None
    assert only['status_all_subbands'] == 'no measurement' and only['no_measurement_reasons'] == only['headline']['reasons']
    # every value key is there in every hour, null without a value, in the record as written too
    assert set(only['headline']) == set(hl) and all(only['headline'][k] is None for k in ds.HEADLINE_VALUES)
    assert json.loads(_text(only['headline']))['D1km_60MHz_vertical_rad2'] is None
    assert only['headline']['data_problem_subbands'] == {'SynScattered': SCATTERED} and only['headline']['sources'] == []
    assert '59MHz, 82MHz' in few[0] and only['headline']['reasons'] == {'SynScattered': few} and only['headline']['left_out_reasons'] == {}, only['headline']['reasons']
    assert only['status_text'] == ds.headline_text(only) and only['status_text'].endswith(
        '; no measurement: data problem (failing: SynScattered: 59MHz, 82MHz)'), only['status_text']
    # the tables: the headline's columns, and the older ones as they were
    nr, no = ds.night_row(rec, 'x.json'), ds.night_row(only, 'x.json')
    assert ds.NIGHT_COLUMNS[:3] == ['date', 'lst', 'status'] and set(nr) <= set(ds.NIGHT_COLUMNS)
    assert nr['status'] == hl['status'] and nr['status_text'] == rec['status_text'] and nr['headline_sources'] == ['SynQuiet'] and nr['headline_fit'] == hl['fit']
    assert json.loads(nr['headline_subbands']) == {'SynQuiet': QUIET_USED}
    assert json.loads(nr['headline_subbands_left_out']) == {'SynQuiet': QUIET_LEFT_OUT} and nr['reasons'] == ''
    assert json.loads(nr['reasons_all_subbands'])['SynQuiet'] == [why]
    assert all(nr['headline_' + k] == hl[k] for k in ds.HEADLINE_VALUES)
    assert nr['status_all_subbands'] == nr['status_above40MHz'] == 'no measurement' and nr['sources_admitted'] == nr['sources_admitted_above40MHz'] == []
    assert not nr.get('beta') and not nr.get(ds._a40('beta'))
    assert no['status'] == 'lower limit' and no['headline_no_value_status'] == 'no measurement: data problem' and no['status_text'] == only['status_text'] and no['headline_beta'] is None and no['headline_fit'] is None
    assert json.loads(no['headline_data_problem_subbands']) == {'SynScattered': SCATTERED}
    assert json.loads(no['reasons']) == only['headline']['reasons']
    rows = {r['source']: r for r in ds.source_rows(rec)}
    q, w = rows['SynQuiet'], rows['SynScattered']
    assert set(q) <= set(ds.SOURCE_COLUMNS) and q['headline_source'] is True and w['headline_source'] is False
    assert q[ds._cens('case')] == c['case'] and q[ds._cens('subbands_left_out')] == QUIET_LEFT_OUT
    assert q[ds._cens('beta')] == c['beta'] and q[ds._cens('admitted')] is True and w[ds._cens('beta')] is None
    assert w[ds._cens('case')] == 'data problem' and w[ds._cens('subbands_below_floor')] == SCATTERED
    REPORT.append(f'a quiet hour (D(1 km) minus the floor not positive at 78 and 82 MHz only), refitted from {len(QUIET_USED)} '
                  f'subbands: ln(D(1 km)/true) {ln["D"]:+.3f}, beta - true {c["beta"] - t["beta"]:+.3f}, ln(r_diff/true) '
                  f'{ln["r"]:+.3f}, alpha {c["alpha"]:.2f}; bit for bit the fit above 40 MHz of the hour without the two '
                  f'subbands; "{ds.headline_text(rec)}"; the other source: "{ds.headline_text(only)}"')


def test_the_headline_is_the_fit_above_40_mhz():
    """Gregg 2026-12-22 (design 3.1).  An hour in which a source is admitted above 40 MHz has that fit as its headline, whatever
    the refit of another source gives: the refitted source keeps its own entry, the same as in the hour without the good
    source, and is mixed into no combination of admitted sources.  An hour the fit over all subbands cannot measure (a
    failure at 23 MHz) is 'measured', and 'no measurement' in that fit's own status, status_all_subbands; an hour that only the
    fit over all subbands measures (phases that fall faster than 1/nu at the top) is the reverse."""
    h, red, recs = quiet_hour()
    rec = recs['SynQuiet', 'SynScattered', 'SynGood']
    hl, c40 = rec['headline'], rec['combined_above_40MHz']
    hi = [b for b in QUIET_BANDS if int(b[:-3]) > 40]
    assert hl['status'] == 'measured' and hl['fit'] == ds.HEADLINE_FIT == 'subbands above 40 MHz', hl
    assert hl['sources'] == c40['sources'] == ['SynGood'] and hl['subbands'] == {'SynGood': hi} and hl['subbands_left_out'] == {'SynGood': []}
    assert all(hl[k] == c40[k] for k in ds.HEADLINE_VALUES)
    assert rec['status'] == 'measured' and rec['status_text'] == ds.headline_text(rec) == 'measured (subbands above 40 MHz: SynGood 9)'
    t = h.truth('SynGood')
    assert abs(hl['D1km_60MHz_vertical_rad2'] * _src(rec, 'SynGood')['slant_factor_sq_mean'] / t['D1km'] - 1) <= TOL['D1km_rel']
    assert _src(rec, 'SynGood')['censored_above_40MHz']['case'] == ds.NOT_NEEDED
    quiet = recs['SynQuiet', 'SynScattered']
    assert _text(_src(rec, 'SynQuiet')) == _text(_src(quiet, 'SynQuiet'))
    assert _text(rec['combined_censored_above_40MHz']) == _text(quiet['combined_censored_above_40MHz'])
    assert rec['combined_censored_above_40MHz']['sources'] == ['SynQuiet']
    # the two fits differ in what they admit: 23 MHz unsolved for a tenth of the hour
    cut = _only(red, ['SynGood'])
    low = next(x for x in cut if x['band'] == '23MHz')
    low['arrays'] = dict(low['arrays'], solved=np.where(np.arange(N_SNAP) < 0.12 * N_SNAP, False, low['arrays']['solved']))
    rec2 = ds.analyze_hour(cut)
    assert rec2['status_all_subbands'] == 'no measurement' and rec2['status'] == rec2['headline']['status'] == 'measured', rec2['status_text']
    assert 'no_measurement_reasons' not in rec2 and list(rec2['no_measurement_reasons_all_subbands']) == ['SynGood']
    nr = ds.night_row(rec2, 'x.json')
    assert nr['status_all_subbands'] == 'no measurement' and nr['status'] == 'measured' and nr['headline_beta'] == nr[ds._a40('beta')] > 0
    assert nr['reasons'] == '' and '23MHz' in nr['reasons_all_subbands'] and nr.get('beta') is None, nr
    # the reverse: the phases at 78 and 82 MHz, about each antenna's hour mean, are 0.75 of a dispersive screen's

    def smaller(x):
        ph = x['arrays']['phasor']
        m = np.nanmean(ph, axis=2, keepdims=True)
        return dict(x, arrays=dict(x['arrays'], phasor=(np.abs(ph) * np.exp(1j * (np.angle(m) + 0.75 * np.angle(ph * np.conj(m))))).astype(ph.dtype)))
    wi = {}
    rec3 = ds.analyze_hour([smaller(x) if x['band'] in ('78MHz', '82MHz') else x for x in _only(red, ['SynGood'])], window_input=wi)
    assert (rec3['status'], rec3['headline']['no_value_status'], rec3['status_all_subbands']) == ('lower limit', 'no measurement', 'measured')
    assert rec3['status_text'].endswith('; no measurement') and (wi['status'], wi['status_all_subbands']) == ('lower limit', 'measured'), wi['status']      # what the 6-hour window's file quotes
    assert 'no_measurement_reasons_all_subbands' not in rec3 and rec3['headline']['beta'] is None and rec3['combined']['beta'] > 0
    assert rec3['no_measurement_reasons']['SynGood'][0].startswith('not dispersive: excess falls as nu^-2.7'), rec3['no_measurement_reasons']
    nr = ds.night_row(rec3, 'x.json')
    assert (nr['status'], nr['status_all_subbands'], nr['reasons_all_subbands']) == ('lower limit', 'measured', ''), nr
    assert 'not dispersive' in nr['reasons'] and nr['headline_beta'] is None and nr['beta'] == rec3['combined']['beta'], nr
    REPORT.append(f'headline: with a source admitted above 40 MHz it is that fit (D(1 km) vertical {hl["D1km_60MHz_vertical_rad2"]:.3e} '
                  f'rad^2, beta {hl["beta"]:.2f}), the refitted source beside it unchanged; a gap at 23 MHz leaves it measured; an hour measured only over all '
                  'subbands is "no measurement"')


def _subband_entries(pattern, slope=-2.0, solved=()):
    """One source's subbands (all with the channels of the ten subbands above 40 MHz, '41MHz' first) and their noise-floor
    results from a pattern: '+' D(1 km) above the floor by an excess that falls as nu^slope, '-' below it, '0' at it, '?'
    not measured, ' ' no file of the subband in the hour.  Two failing subbands below 40 MHz come first: they have no say above 40 MHz.  solved: the subbands
    (indices of the pattern) solved in too few snapshots; the others are solved in exactly the fraction that is enough."""
    bands = ['18MHz', '27MHz'] + [b for b in cfg.SUBBAND_FREQ_HZ if band_channels(b).min() > 40e6]
    f = [float(band_channels(b).mean()) for b in bands]
    pattern = '--' + pattern
    assert len(pattern) == len(bands) == 12
    ex = {'+': 1.0, '-': -1.0, '0': 0.0, '?': float('nan'), ' ': 0.0}
    per = [dict(band=b, freq_mean_hz=x, excess_rad2=ex[p] * 0.01 * (x / 60e6) ** slope) for b, x, p in zip(bands, f, pattern)]
    sub = [dict(band=b, freq_min_hz=float(band_channels(b).min()), present=True, solved_fraction=0.5 if i - 2 in solved else ds.MIN_SOLVED_FRACTION)
           for i, b in enumerate(bands)]
    sub, per, bands = ([x for x, p in zip(y, pattern) if p != ' '] for y in (sub, per, bands))
    return sub, per, bands[2:]


def _censored(pattern, admitted=False, **kw):
    """_censored_fit's answer for a pattern of _subband_entries, with the joint fit itself replaced by a note of its subbands."""
    sub, per, bands = _subband_entries(pattern, **kw)
    real, fits = ds._joint_above, []

    def noted(entry, idx, *a, **k):
        fits.append([sub[i]['band'] for i in idx])
        entry.update(beta=1.7)
    ds._joint_above = noted
    try:
        out = ds._censored_fit(sub, per, dict(admitted=admitted, reasons=['reason of the fit above 40 MHz']),
                               *[None] * 8)
    finally:
        ds._joint_above = real
    assert out['admitted'] is (out['case'] == ds.CENSORED and not out['reasons'])
    assert fits == ([out['subbands']] if out['case'] == ds.CENSORED else []), (pattern, fits)
    assert ('beta' in out) is (out['case'] == ds.CENSORED)
    return out, bands


def test_only_failures_in_the_highest_subbands_are_refitted():
    """Design 3.3.  Which patterns of the noise-floor test are a quiet hour's and which a data problem, on hand-made results: the
    joint fit is replaced by a note of the subbands it was given."""
    n = ds.REFIT_MIN_SUBBANDS
    for good in range(n, 10):                                         # the highest 1 ... 10 - n subbands below the floor
        c, bands = _censored('+' * good + '-' * (10 - good))
        assert c['case'] == ds.CENSORED and c['admitted'] and c['subbands'] == bands[:good], (good, c)
        assert c['subbands_left_out'] == bands[good:] and abs(c['alpha'] + 2) < 1e-9, (good, c)
    for good in range(3, n):                                          # fewer than the calibration allows: refitted, not reported
        c, bands = _censored('+' * good + '-' * (10 - good))
        assert c['case'] == ds.CENSORED and not c['admitted'] and c['beta'] == 1.7 and c['subbands'] == bands[:good], (good, c)
        assert len(c['reasons']) == 1 and f'the refit has {good} subbands and is reported from {n} on' in c['reasons'][0], c['reasons']
        assert ', '.join(bands[good:]) in c['reasons'][0] and c['subbands_left_out'] == bands[good:], c['reasons']
    c, bands = _censored('+' * 9 + '0')                              # D(1 km) equal to the floor is not above it
    assert c['case'] == ds.CENSORED and c['subbands_left_out'] == ['82MHz']
    # nearly everywhere, everywhere, scattered, in the middle, at the low end: a data problem, and the subbands are named
    for pattern in ('++--------', '-' * 10, '++++-+++--', '++++--++++', '-+++++++++', '+++++++-+-'):
        c, bands = _censored(pattern)
        failing = [b for b, p in zip(bands, pattern) if p == '-']
        assert c['case'] == ds.DATA_PROBLEM and c['subbands_below_floor'] == failing, (pattern, c)
        assert ', '.join(failing) in c['reasons'][0] and c['subbands'] == c['subbands_left_out'] == [], (pattern, c['reasons'])
    # not measured is not below the floor, wherever it is
    for pattern in ('++++++++??', '+++?++++++', '+++++++-?-', '++++++++?-', '?' * 10):
        c, bands = _censored(pattern)
        unknown = [b for b, p in zip(bands, pattern) if p == '?']
        assert c['case'] == ds.DATA_PROBLEM and c['subbands_not_measured'] == unknown, (pattern, c)
        assert ', '.join(unknown) in c['reasons'][0] and 'not measured' in c['reasons'][0], (pattern, c['reasons'])
    # the alpha test alone fails: no subband is left out for it, and the source's own reasons stand
    c, _ = _censored('+' * 10, slope=-3.0)
    assert c['case'] == ds.OTHER_REASON and c['reasons'] == ['reason of the fit above 40 MHz'] and c['subbands_left_out'] == []
    # a subband solved in too few snapshots is a data problem and is named for that, not as below the floor, whatever its own
    # result says and wherever it is: in the middle, beside subbands below the floor, and the highest one
    for pattern, solved, says in (('++++++++++', (3,), []), ('+++-++++++', (3,), []), ('+++++++++-', (9,), []), ('+++++++++?', (9,), []),
                                  ('++++++++--', (3,), ['D(1 km) minus the floor is not positive in 78MHz, 82MHz']),
                                  ('++++++++--', (9,), ['D(1 km) minus the floor is not positive in 78MHz'])):
        c, bands = _censored(pattern, solved=solved)
        first = 'solved in fewer than 90% of the snapshots in ' + ', '.join(bands[i] for i in solved)
        assert c['case'] == ds.DATA_PROBLEM and c['reasons'] == [first] + says, (pattern, solved, c)
        assert c['subbands_not_solved'] == [bands[i] for i in solved] and c['subbands'] == c['subbands_left_out'] == [], c
        assert not set(c['subbands_not_solved']) & set(c['subbands_below_floor'] + c['subbands_not_measured'] + c['subbands_above_floor']), c
    # solved in too few snapshots of EVERY subband (a source that rises or sets): neither the floor's matter nor a data problem
    c, bands = _censored('+' * 8 + '--', solved=range(10))
    assert c['case'] == ds.NOT_SOLVED and c['subbands_not_solved'] == bands and c['subbands_below_floor'] == [], c
    assert c['reasons'] == ['solved in fewer than 90% of the snapshots in ' + ', '.join(bands)], c['reasons']
    # an unmeasured subband below subbands under the floor: a data problem that names each for what it is
    c, _ = _censored('++++?+++--')
    assert c['case'] == ds.DATA_PROBLEM and c['subbands_not_measured'] == ['59MHz'] and c['subbands_below_floor'] == ['78MHz', '82MHz'], c
    # an admitted fit above 40 MHz needs no refit
    c, _ = _censored('+' * 10, admitted=True)
    assert c['case'] == ds.NOT_NEEDED and c['reasons'] == [] and not c['admitted']
    # in the refit only the shallow side of the alpha test refuses, over ITS subbands; alpha is recorded either way
    for slope, ok in ((-6.0, True), (-3.0, True), (-1.55, True), (-1.45, False), (0.0, False)):
        c, bands = _censored('+' * 8 + '--', slope=slope)
        assert c['case'] == ds.CENSORED and c['admitted'] is ok and abs(c['alpha'] - slope) < 1e-9 and c['subbands'] == bands[:8], (slope, c)
        assert c['reasons'] == [] if ok else (len(c['reasons']) == 1 and c['reasons'][0].startswith('not dispersive')
                                              and 'more slowly than nu^-1.5' in c['reasons'][0]), (slope, c['reasons'])
    # the measurement gate's reasons refuse the refit, beside the values they are about (the fit itself is hand-made)
    sub, per, _ = _subband_entries('+' * 8 + '--')
    sub = [dict(x, x1=1.0, xn=1.0, x3=1.0) for x in sub]
    fake = dict(tec_fit=lambda *a: {'dT': np.zeros((3, 4))}, _delete_block=lambda *a: None,
                _joint_values=lambda *a: dict(reasons=['a parameter at its bound'], fit=0, bins=0, blocks=0, beta=1.7))
    real = {k: getattr(ds, k) for k in fake}
    try:
        for k, f in fake.items():
            setattr(ds, k, f)
        c = ds._censored_fit(sub, per, dict(admitted=False, reasons=['the other fit']), *[np.zeros((12, 1))] * 2, *[None] * 6)
    finally:
        for k, f in real.items():
            setattr(ds, k, f)
    assert c['case'] == ds.CENSORED and c['reasons'] == ['a parameter at its bound'] and not c['admitted'] and c['beta'] == 1.7, c
    REPORT.append(f'the noise-floor test above 40 MHz on hand-made patterns: failures in the highest 1 to {10 - n} of 10 subbands '
                  f'are refitted and reported, in the highest {11 - n} to 7 refitted and not reported; scattered, middle, low-end, '
                  'nearly everywhere (fewer than 3 pass) and not-measured ones are '
                  f'a data problem, and so is a subband solved in too few snapshots, named for that; the alpha test alone is neither; the refit is refused '
                  'when its excess falls more slowly than nu^-1.5, not when it falls faster than nu^-2.5')


def test_one_bad_subband_at_82_mhz():
    """What one bad subband at the high end makes of an hour whose source is good everywhere else: solved in 0% of the snapshots,
    or absent from the 82 MHz file, a measured value from the other eight that names 82 MHz with the reason, and does not call it
    below the noise floor (until version 1.8: no value); it is the value of the hour without the 82 MHz FILE, which is
    an ordinary fit from the subbands that are there, whose number the status text gives.  (Below the floor: a refit without it,
    test_a_quiet_hour_is_refitted_without_its_highest_subbands.)"""
    red = _only(quiet_hour()[1], ['SynGood'])
    top = lambda x: x['band'] == '82MHz'                              # noqa: E731
    unsolved = [dict(x, arrays=dict(x['arrays'], solved=np.zeros_like(x['arrays']['solved']))) if top(x) else x for x in red]
    renamed = [dict(x, names=['SynOther']) if top(x) else x for x in red]
    without = ds.analyze_hour([x for x in red if not top(x)])
    assert without['status'] == 'measured' and '82MHz' in without['subbands_missing'], without['status_text']
    assert without['status_text'] == 'measured (subbands above 40 MHz: SynGood 8)' and without['headline']['fit'] == ds.HEADLINE_FIT
    assert without['headline']['left_out_reasons'] == {'SynGood': {}}
    for what, hour in (('solved in 0%', unsolved), ('absent from the file', renamed)):
        rec = ds.analyze_hour(hour)
        s, hl = _src(rec, 'SynGood'), rec['headline']
        c = s['censored_above_40MHz']
        assert c['case'] == ds.DATA_PROBLEM and c['reasons'] == ['solved in fewer than 90% of the snapshots in 82MHz'], (what, c)
        assert s['solved_fraction_by_subband']['82MHz'] == 0.0 and rec['subbands_missing'] == [b for b in cfg.ALL_SUBBANDS if b not in QUIET_BANDS], what
        assert rec['status_text'] == 'measured, bad subbands left out (subbands above 40 MHz: SynGood 8, left out 82MHz)', (what, rec['status_text'])
        assert hl['left_out_reasons'] == {'SynGood': {'82MHz': 'solved in 0% of the snapshots'}} and hl['no_value_status'] is None, (what, hl)
        assert not _differs({k: hl[k] for k in ds.HEADLINE_VALUES}, {k: without['headline'][k] for k in ds.HEADLINE_VALUES}), what
    REPORT.append(f'82 MHz solved in 0% of the snapshots, or without the source: "{rec["status_text"]}", the value of the hour '
                  f'without its file: "{without["status_text"]}"')


def _good(pattern, longest=1500.0, admitted=False, n_solved=0.5, **kw):
    """_good_subbands_fit's answer for a pattern of _subband_entries ('/': not measured, as the baselines end at 852 m), with the
    joint fit itself replaced by a note of its subbands; also the subbands above 40 MHz and the subbands the fit was given."""
    sub, per, bands = _subband_entries(pattern.replace('/', '?'), **kw)
    for e, p in zip(per[2:], pattern.replace(' ', '')):
        e['longest_bin_m'] = 852.4 if p == '/' else longest
    real, fits = ds._joint_above, []

    def noted(entry, idx, *a, **k):
        fits.append([sub[i]['band'] for i in idx])
        entry.update(beta=1.7)
        entry['reasons'].extend(kw.get('gate', ()))
    ds._joint_above = noted
    try:
        cens = ds._censored_fit(sub, per, dict(admitted=admitted, reasons=['reason of the fit above 40 MHz']), *[None] * 8)
        fits.clear()
        out = ds._good_subbands_fit(sub, per, cens, *[None] * 8)
    finally:
        ds._joint_above = real
    assert out['admitted'] is (out['tried'] and not out['reasons']) and out['tried'] is (cens['case'] == ds.DATA_PROBLEM), (pattern, out)
    assert ('beta' in out) is bool(fits) and fits in ([], [out['subbands']]) and list(out['left_out_reasons']) == out['subbands_left_out']
    return out, bands


def test_only_a_data_problem_is_fitted_from_the_good_subbands():
    """Gregg 2026-12-25.  On hand-made results: which subbands are good, what is said of the bad ones, how many good ones are
    needed, and that a source with a value, or whose highest subbands alone are below the floor, is never fitted this way."""
    n, m, most = ds.REFIT_MIN_SUBBANDS, ds.REFIT_MIN_SUBBANDS_NO_OUTER, ds.MAX_BAD_SUBBANDS
    assert (n, m, most) == (7, 5, 2)
    floor, unmeasured, outer = 'D(1 km) is not above the noise floor', 'D(1 km) or its floor is not measured', (
        'outer antennas missing: no baselines of 1 km, the longest are 852 m')
    for pattern, solved in (('++++-++++-', ()), ('++++++////', ()), ('-+++++++++', ()), ('+++0+++?++', ()), ('++-+++++++', (7,)), ('+++++++++-', (9,)),
                            ('++++-+////', ()), ('+/++-++-++', ()), ('/+++++++++', (8,))):
        g, bands = _good(pattern, solved=solved)
        want = {b: 'solved in 50% of the snapshots' if i in solved else {'-': floor, '0': floor, '?': unmeasured, '/': outer}[p]
                for i, (b, p) in enumerate(zip(bands, pattern)) if p != '+' or i in solved}
        assert g['left_out_reasons'] == want and g['subbands_left_out'] == list(want) and g['subbands'] == [b for b in bands if b not in want], (pattern, g)
        assert g['admitted'] and g['beta'] == 1.7 and abs(g['alpha'] + 2) < 1e-9, (pattern, g)
    # no baselines at all in a subband is not a missing outer antenna
    assert set(_good('++++++++??', longest=None)[0]['left_out_reasons'].values()) == {unmeasured}
    # at most two bad subbands, whatever is wrong with them; those without the outer antennas are not counted
    for pattern, solved, bad in (('+++++-+-+-', (), 3), ('-----+++++', (), 5), ('+?+++++-++', (8,), 3), ('-+-+-+++//', (), 3), ('+-+++0+?+/', (), 3)):
        g, bands = _good(pattern, solved=solved)
        named = [b for i, (b, p) in enumerate(zip(bands, pattern)) if p in '-0?' or i in solved]
        assert len(named) == bad and not g['admitted'] and g['beta'] == 1.7, (pattern, g)
        assert g['reasons'][0] == f'{bad} bad subbands above 40 MHz ({", ".join(named)}): a value is reported with at most 2', (pattern, g['reasons'])
        assert len(g['reasons']) == 1 + (len(g['subbands']) < (m if '/' in pattern else n)), (pattern, g['reasons'])
    # the number of good subbands: 7, as in the refit of a quiet hour ...
    for pattern, good in (('+++-+-+++ ', 7), (' ++-+-+++ ', 6)):
        g, _ = _good(pattern)
        assert g['admitted'] is (good >= n) and len(g['subbands']) == good and g['beta'] == 1.7, (pattern, g)
        assert g['reasons'] == ([] if good >= n else [f'{good} good subbands above 40 MHz: a value is reported from 7 on']), (pattern, g)
    # ... and 5 where the outer antennas are missing
    for good in range(10):
        g, bands = _good('/' * (10 - good) + '+' * good)
        assert g['tried'] and g['admitted'] is (good >= m) and ('beta' in g) is (good >= 3) and g['subbands'] == bands[10 - good:], (good, g)
        assert g['reasons'] == ([] if good >= m else [f'{good} good subbands above 40 MHz: a value is reported from 5 on']), (good, g)
    # both sides of the alpha test refuse, over the good subbands alone, as in the fit over all of them
    for slope, ok in ((-6.0, False), (-2.51, False), (-2.49, True), (-1.51, True), (-1.49, False), (1.0, False)):
        g, _ = _good('++++-++++-', slope=slope)
        assert g['admitted'] is ok and abs(g['alpha'] - slope) < 1e-9 and g['beta'] == 1.7, (slope, g)
        assert g['reasons'] == ([] if ok else [f'not dispersive: excess falls as nu^{slope:.2f}, outside -2.0 +/- 0.5']), (slope, g['reasons'])
    # never tried: an admitted source, a quiet hour, the alpha test alone, a source that is not solved anywhere
    for pattern, kw in (('++++-++++-', dict(admitted=True)), ('+' * 8 + '--', {}), ('+' * 3 + '-' * 7, {}), ('+' * 10, dict(slope=-3.0)),
                        ('+' * 10, dict(solved=range(10)))):
        g, _ = _good(pattern, **kw)
        assert not g['tried'] and not g['admitted'] and g['subbands'] == g['reasons'] == [] and g['left_out_reasons'] == {}, (pattern, g)
    # the measurement gate's reasons refuse this fit as they refuse the others
    sub, per, _ = _subband_entries('++++-++++-')
    sub = [dict(x, x1=1.0, xn=1.0, x3=1.0) for x in sub]
    fake = dict(tec_fit=lambda *a: {'dT': np.zeros((3, 4))}, _delete_block=lambda *a: None,
                _joint_values=lambda *a: dict(reasons=['a parameter at its bound'], fit=0, bins=0, blocks=0, beta=1.7))
    real = {k: getattr(ds, k) for k in fake}
    try:
        for k, f in fake.items():
            setattr(ds, k, f)
        cens = ds._censored_fit(sub, per, dict(admitted=False, reasons=['the other fit']), *[np.zeros((12, 1))] * 2, *[None] * 6)
        g = ds._good_subbands_fit(sub, per, cens, *[np.zeros((12, 1))] * 2, *[None] * 6)
    finally:
        for k, f in real.items():
            setattr(ds, k, f)
    assert g['tried'] and g['reasons'] == ['a parameter at its bound'] and not g['admitted'], g


def test_an_hour_with_bad_subbands_is_measured_from_its_good_ones():
    """Gregg 2026-12-25: an hour with one or two bad subbands, or without the outer antennas in some of them, gets a measured value
    from its good subbands, the bad ones named.  The source that fails at 59 and 82 MHz is fitted without them: the value of its own
    screen, and the same as the fit above 40 MHz of the same hour without these subbands.  It never takes the place of another
    value: not of a fit above 40 MHz, nor of a refit without the highest subbands."""
    h, red, recs = quiet_hour()
    one = _only(red, ['SynScattered'])
    rec = ds.analyze_hour(one)
    s, hl = _src(rec, 'SynScattered'), rec['headline']
    g, used = s['good_above_40MHz'], [b for b in QUIET_USED + QUIET_LEFT_OUT if b not in SCATTERED]
    assert g['admitted'] and g['reasons'] == [] and g['subbands'] == used and g['subbands_left_out'] == SCATTERED, g
    t = h.truth('SynScattered')
    ln = {'D': math.log(g['D1km_60MHz_slant_rad2'] / t['D1km']), 'r': math.log(g['r_diff_60MHz_slant_m'] / t['r_diff_60MHz_slant_m'])}
    assert abs(ln['D']) <= TOL['D1km_rel'] and abs(g['beta'] - t['beta']) <= TOL['beta'] and abs(ln['r']) <= TOL['ln_r_diff'], (ln, g['beta'], t['beta'])
    cut = _src(ds.analyze_hour(_only(red, ['SynScattered'], [b for b in QUIET_BANDS if b not in SCATTERED])), 'SynScattered')
    assert cut['above_40MHz']['admitted'] and not cut['good_above_40MHz']['tried']
    assert not _differs({k: g[k] for k in cut['above_40MHz']}, cut['above_40MHz'])
    # the hour: its status, its value, and the subbands left out with the reason of each
    why = {b: 'D(1 km) is not above the noise floor' for b in SCATTERED}
    assert rec['status'] == hl['status'] == ds.MEASURED_GOOD == 'measured, bad subbands left out' and hl['fit'] == ds.HEADLINE_FIT_GOOD
    assert hl['sources'] == ['SynScattered'] and hl['subbands'] == {'SynScattered': used} and hl['subbands_left_out'] == {'SynScattered': SCATTERED}
    assert hl['left_out_reasons'] == {'SynScattered': why} and hl['lower_limit'] is hl['no_value_status'] is None and hl['reasons'] == {}
    assert all(hl[k] == rec['combined_good_above_40MHz'][k] is not None for k in ds.HEADLINE_VALUES) and 'no_measurement_reasons' not in rec
    assert rec['status_text'] == 'measured, bad subbands left out (subbands above 40 MHz: SynScattered 7, left out 59MHz, 82MHz)', rec['status_text']
    said, used_here = rec['good_subbands_fit'], rec['settings']
    assert (said['most_bad_subbands'], said['minimum_subbands'], said['minimum_subbands_where_outer_antennas_are_missing']) == (2, 7, 5)
    assert (used_here['MAX_BAD_SUBBANDS'], used_here['REFIT_MIN_SUBBANDS'], used_here['REFIT_MIN_SUBBANDS_NO_OUTER']) == (2, 7, 5)
    # its value agrees with the limit that its source had without it
    x = s['limit_above_40MHz']
    assert hl['D1km_60MHz_vertical_rad2'] < x['D1km_60MHz_vertical_upper_rad2'] and hl['r_diff_60MHz_m'] > x['r_diff_60MHz_lower_m'], (hl, x)
    # the tables
    row, q = ds.night_row(rec, 'x.json'), ds.source_rows(rec)[0]
    assert set(row) <= set(ds.NIGHT_COLUMNS) and json.loads(row['headline_left_out_reasons']) == {'SynScattered': why} and row['outer_antennas_missing'] == []
    assert row['headline_beta'] == hl['beta'] and 'lower_limit_source' not in row and row['status'] == hl['status'] and row['status_above40MHz'] == 'no measurement'
    assert set(q) <= set(ds.SOURCE_COLUMNS) and q[ds._good('beta')] == g['beta'] and q[ds._good('subbands_left_out')] == SCATTERED
    assert q[ds._good('tried')] is True and q['headline_source'] is True and q['r_diff_60MHz_vertical_goodSubbands_extrapolated'] is True
    # beside a source with another value: its own entry is the same, and the hour's value is the other's
    for names, status in ((('SynQuiet', 'SynScattered'), ds.MEASURED_CENSORED), (('SynQuiet', 'SynScattered', 'SynGood'), ds.MEASURED)):
        other = recs[names]
        assert other['status'] == status and other['headline']['sources'] == [names[-1] if status == ds.MEASURED else 'SynQuiet'], names
        assert _text(_src(other, 'SynScattered')['good_above_40MHz']) == _text(g) and other['headline']['left_out_reasons'] == (
            {'SynGood': {}} if status == ds.MEASURED else {'SynQuiet': {b: 'D(1 km) is not above the noise floor' for b in QUIET_LEFT_OUT}}), names
    # the outer antennas off the air in the three highest subbands: named, with the length of the baselines that are left
    enu, off = positions()[1], ['73MHz', '78MHz', '82MHz']
    inner = np.hypot(*(enu[:, :2] - np.median(enu[:, :2], axis=0)).T) < 330.0
    gone = [dict(x, arrays=dict(x['arrays'], phasor=np.where(inner[None, :, None], x['arrays']['phasor'], 0))) if x['band'] in off else x
            for x in _only(red, ['SynGood'])]
    rec = ds.analyze_hour(gone)
    hl, m = rec['headline'], rec['outer_antennas_missing']
    assert list(m) == off and 400 < min(m.values()) and max(m.values()) < 700 and rec['status'] == ds.MEASURED_GOOD, (m, rec['status_text'])
    assert hl['left_out_reasons'] == {'SynGood': {b: f'outer antennas missing: no baselines of 1 km, the longest are {m[b]:.0f} m' for b in off}}, hl
    assert rec['status_text'].endswith(f'SynGood 6, left out 73MHz, 78MHz, 82MHz); outer antennas missing in 73MHz, 78MHz, 82MHz (longest baselines '
                                       f'{max(m.values()):.0f} m)'), rec['status_text']
    assert ds.night_row(rec, 'x.json')['outer_antennas_missing'] == off
    full = _src(recs['SynQuiet', 'SynScattered', 'SynGood'], 'SynGood')['above_40MHz']
    assert abs(math.log(hl['D1km_60MHz_vertical_rad2'] / full['D1km_60MHz_vertical_rad2'])) < 0.05, (hl, full['D1km_60MHz_vertical_rad2'])
    REPORT.append(f'an hour whose source fails at 59 and 82 MHz, fitted from its 7 good subbands: ln(D(1 km)/true) {ln["D"]:+.3f}, beta - true '
                  f'{g["beta"] - t["beta"]:+.3f}, ln(r_diff/true) {ln["r"]:+.3f}; the same as the fit above 40 MHz of the hour without the two; '
                  f'without the outer antennas in three subbands: "{rec["status_text"]}"')


def test_a_value_with_a_large_error_has_the_limit_beside_it():
    """Review 2026-12-26 (45 +- 49 km had taken the place of "at least 35.1 km"): where the error of r_diff(60 MHz) exceeds half of the
    value, whichever fit it comes from, the hour's lower limit is kept beside it, in the headline and in the night table.  The value
    and the status stay what they are; without a limit the reason is given."""
    rec = quiet_hour()[2]['SynQuiet', 'SynScattered', 'SynGood']
    none, src = {'sources': [], 'n_sources': 0, 'reasons': []}, rec['sources']
    want, why = ds._hour_limit(src)
    assert want and why is None and rec['headline']['limit_beside_value'] is rec['headline']['no_limit_reason'] is None, (want, why)
    for i, status in ((0, ds.MEASURED), (2, ds.MEASURED_GOOD)):
        for share, beside in ((0.499, False), (0.501, True)):
            c = dict(rec['combined_above_40MHz'], sources=['SynGood'] if i == 0 else ['SynScattered'])
            c['r_diff_60MHz_err_widened_jackknife_m'] = share * c['r_diff_60MHz_m']
            h = ds._headline(src, *(c if k == i else none for k in range(3)))
            assert h['limit_beside_value'] == (want if beside else None) and h['no_limit_reason'] is None, (status, share, h)
            assert h['status'] == status and h['lower_limit'] is None and all(h[k] == c[k] for k in ds.HEADLINE_VALUES), (status, share, h)
            row = ds.night_row(dict(rec, headline=h), 'x.json')
            assert {k: row.get('lower_limit_' + k) for k in want} == (want if beside else dict.fromkeys(want)), row
            assert row['headline_r_diff_60MHz_m'] == c['r_diff_60MHz_m'] and row['status'] == rec['status']
    low = [dict(s, limit_above_40MHz=dict(s['limit_above_40MHz'], elevation_mean_deg=ds.LIMIT_MIN_ELEVATION_DEG - 1)) for s in src]
    h = ds._headline(low, none, none, dict(c, sources=['SynScattered']))
    assert h['limit_beside_value'] is None and h['no_limit_reason'].startswith('no source solved above 40 MHz at a mean elevation of 30 deg'), h
    assert h['r_diff_60MHz_m'] == c['r_diff_60MHz_m'] and h['status'] == ds.MEASURED_GOOD


def test_the_columns_of_earlier_tables_come_first():
    """The night and source tables begin with the columns of version 1.5 (record schema 6), in their order, with the scales at 23, 46 and
    73 MHz where that version had the one at 150 MHz (Gregg 2026-12-27); every other new column comes after them.  Pinned as the checksum
    of the names joined by commas, taken from version 1.5's code."""
    import hashlib

    def as_before(columns):
        """``columns`` with the three scales, which stand together and in this order, taken back to the one at 150 MHz."""
        out, quoted = [], [[c.replace('r_diff_23MHz', q) for c in columns if 'r_diff_23MHz' in c] for q in ds.QUOTED_SCALES]
        for c in columns:
            if not any(q in c for q in ds.QUOTED_SCALES):
                out.append(c)
            elif 'r_diff_23MHz' in c:
                out.append(c.replace('r_diff_23MHz', 'r_diff_150MHz'))
        assert [[c for c in columns if q in c] for q in ds.QUOTED_SCALES] == quoted and len(columns) == len(out) + 2 * len(quoted[0]) > len(out)
        return out
    for columns, n, want in ((as_before(ds.NIGHT_COLUMNS), 87, 'b7ad2c842cd3179854e72bcdf2d2d1afb62171c8bd1698b47bb17f75de5414ff'),
                             (as_before(ds.SOURCE_COLUMNS), 72, 'bc941118d12f29b921cee926a034c65b4111b29904c1ab7efeef9c3c886f71ca')):
        assert hashlib.sha256(','.join(columns[:n]).encode()).hexdigest() == want, columns[:n]
        assert len(set(columns)) == len(columns) > n
    assert {'status_text', 'headline_beta', 'status_all_subbands', 'reasons_all_subbands'} <= set(as_before(ds.NIGHT_COLUMNS)[87:])
    assert not {'headline_status', 'headline_reasons'} & set(ds.NIGHT_COLUMNS)             # one status, the hour's


def test_the_headline_without_a_value():
    """What the headline says when there is no value, on hand-made entries: a data problem is named only when no source gives a
    value; a source refused for another reason keeps its reasons; and admitted sources whose combined fit fails the
    measurement gate give no value, no refit in their place and the gate's reasons."""
    def src(name, case, admitted=False, admitted40=False, reasons=(), below=(), unknown=(), unsolved=(), good=(), not_good=()):
        return {'good_above_40MHz': {'tried': case == ds.DATA_PROBLEM, 'admitted': bool(good) and not not_good, 'subbands': list(good),
                                     'subbands_left_out': ['59MHz'] if good else [], 'left_out_reasons': {'59MHz': 'bad'} if good else {},
                                     'reasons': list(not_good)},
                'source': name, 'above_40MHz': {'admitted': admitted40, 'subbands': ['41MHz', '82MHz'], 'reasons': [] if admitted40 else ['why ' + name]},
                'censored_above_40MHz': {'case': case, 'admitted': admitted, 'reasons': list(reasons), 'subbands': ['41MHz'] if case == ds.CENSORED else [],
                                         'subbands_left_out': ['82MHz'] if case == ds.CENSORED else [],
                                         'subbands_below_floor': list(below), 'subbands_not_measured': list(unknown),
                                         'subbands_not_solved': list(unsolved)}}
    none = lambda h: h['fit'] is None and all(h[k] is None for k in ds.HEADLINE_VALUES)          # noqa: E731

    def comb(names=(), reasons=()):
        return dict({k: 1.0 for k in ds.HEADLINE_VALUES}, sources=list(names), n_sources=len(names), reasons=list(reasons))
    other = src('A', ds.OTHER_REASON, reasons=['why A'])
    prob = src('B', ds.DATA_PROBLEM, reasons=['59MHz fails'], below=['59MHz'])
    cens = src('C', ds.CENSORED, admitted=True, below=['82MHz'])
    cens_refused = src('D', ds.CENSORED, reasons=['not dispersive'], below=['82MHz'])
    good = src('E', ds.NOT_NEEDED, admitted40=True)
    h = ds._headline([other, cens_refused], comb(), comb(), comb())
    assert h['status'] == 'no measurement' and none(h), h
    assert h['reasons'] == {'A': ['why A'], 'D': ['not dispersive']} and h['data_problem_subbands'] == {}
    h = ds._headline([other, prob, cens_refused], comb(), comb(), comb())
    assert h['status'] == 'no measurement: data problem' and h['data_problem_subbands'] == {'B': ['59MHz']}
    assert h['reasons'] == {'A': ['why A'], 'B': ['59MHz fails', 'why B'], 'D': ['not dispersive']}, h['reasons']
    h = ds._headline([prob, cens], comb(), comb(['C']), comb())
    assert h['status'] == ds.MEASURED_CENSORED and h['subbands_left_out'] == {'C': ['82MHz']} and h['beta'] == 1.0
    h = ds._headline([prob, cens, good], comb(['E'], ['combined fit: beta at its bound']), comb(['C']), comb(['H']))
    assert h['status'] == 'no measurement' and none(h) and h['sources'] == ['E'], h
    assert h['reasons']['combined'] == ['combined fit: beta at its bound'] and 'E' not in h['reasons'], h['reasons']
    h = ds._headline([prob, cens], comb(), comb(['C'], ['combined fit: beta at its bound']), comb(['H']))
    assert h['status'] == 'no measurement' and none(h) and h['reasons']['combined'] == ['combined fit: beta at its bound']
    # an admitted source and a reported refit in one hour: the value is the admitted fit's, never the refit's
    ordinary, refit = comb(['E']), dict(comb(['C']), beta=9.0)
    h = ds._headline([cens, good], ordinary, refit, comb())
    assert (h['status'], h['fit'], h['sources'], h['beta']) == ('measured', ds.HEADLINE_FIT, ['E'], 1.0), h
    # the fit of the good subbands comes last: after an admitted source and after a refit without the highest subbands
    left = src('H', ds.DATA_PROBLEM, reasons=['59MHz fails'], below=['59MHz'], good=['41MHz', '50MHz', '55MHz'])
    third = dict(comb(['H']), beta=5.0)
    for entries, args, want in (([left, prob], (comb(), comb(), third), (ds.MEASURED_GOOD, ds.HEADLINE_FIT_GOOD, ['H'], 5.0)),
                                ([left, cens], (comb(), refit, third), (ds.MEASURED_CENSORED, ds.HEADLINE_FIT_CENSORED, ['C'], 9.0)),
                                ([left, cens, good], (ordinary, refit, third), ('measured', ds.HEADLINE_FIT, ['E'], 1.0))):
        h = ds._headline(entries, *args)
        assert (h['status'], h['fit'], h['sources'], h['beta']) == want and h['reasons'] == {} and h['no_value_status'] is None, h
    h = ds._headline([left], comb(), comb(), third)
    assert h['subbands'] == {'H': ['41MHz', '50MHz', '55MHz']} and h['left_out_reasons'] == {'H': {'59MHz': 'bad'}} and h['subbands_left_out'] == {'H': ['59MHz']}
    # refused, or its combined fit is: no value, and the reasons of both
    h = ds._headline([src('I', ds.DATA_PROBLEM, reasons=['59MHz fails'], below=['59MHz'], good=['41MHz', '50MHz', '55MHz'], not_good=['not dispersive'])],
                     comb(), comb(), comb())
    assert h['status'] == 'no measurement: data problem' and none(h) and h['reasons'] == {'I': ['59MHz fails', 'not dispersive']}, h
    h = ds._headline([src('J', ds.DATA_PROBLEM, reasons=['59MHz fails'], below=['59MHz'], not_good=['2 good subbands'])], comb(), comb(), comb())
    assert h['reasons'] == {'J': ['59MHz fails', 'why J', '2 good subbands']}, h
    h = ds._headline([left], comb(), comb(), comb(['H'], ['combined fit: beta at its bound']))
    assert none(h) and h['no_value_status'] == 'no measurement' and h['reasons']['combined'] == ['combined fit: beta at its bound'], h
    # a data problem names the subbands below the floor, those without a measured D(1 km) and those not solved
    p3 = src('F', ds.DATA_PROBLEM, reasons=['three kinds'], below=['59MHz'], unknown=['64MHz'], unsolved=['69MHz'])
    h = ds._headline([p3], comb(), comb(), comb())
    assert h['data_problem_subbands'] == {'F': ['59MHz', '64MHz', '69MHz']}, h
    assert ds.headline_text({'headline': h, 'subbands': [], 'outer_antennas_missing': {}}) == ('no measurement: data problem (failing: F: 59MHz, 64MHz, 69MHz); no lower limit: no source '
                                                 'solved above 40 MHz at a mean elevation of 30 deg or higher')
    # the fit's own sentence on the floor covers subbands that are not solved too: it does not stand beside their own reason
    for case, status in ((ds.NOT_SOLVED, 'no measurement'), (ds.DATA_PROBLEM, 'no measurement: data problem')):
        g = src('G', case, reasons=['solved in fewer than 90% of the snapshots in 82MHz'], unsolved=['82MHz'])
        g['above_40MHz']['reasons'] = ['solved in fewer than 90% of the snapshots in 82MHz',
                                       'D(1 km) minus the floor is not positive (or not measured) in 82MHz', 'not dispersive']
        h = ds._headline([g], comb(), comb(), comb())
        assert h['status'] == status and h['reasons'] == {'G': ['solved in fewer than 90% of the snapshots in 82MHz', 'not dispersive']}, h
    REPORT.append('headline without a value: "no measurement: data problem" only when no source gives a value; the gate\'s '
                  'refusal of the combined fit is not replaced by a refit')


def test_an_hour_without_a_value_gives_a_lower_limit():
    """Gregg 2026-12-25: an hour that cannot be measured still bounds the scale.  The hour whose one source fails at 59 and 82
    MHz and has two good subbands only (a data problem) has the status 'lower limit': D(1 km) of the source's own screen lies below the bound and its r_diff
    above the limit; no measured value exists anywhere, and the reason stays.  An hour with a value has no limit in its headline.
    Every source has its own limit in every hour.  With the outer antennas missing the bound is read at the longest baselines."""
    h, red, recs = quiet_hour()
    only, rec = recs['few'], recs['SynQuiet', 'SynScattered']
    hl = only['headline']
    x, t = hl['lower_limit'], h.truth('SynScattered')
    s = _src(only, 'SynScattered')
    e, m2 = s['limit_above_40MHz'], s['slant_factor_sq_mean']
    assert only['status'] == hl['status'] == ds.LOWER_LIMIT == 'lower limit' and x['source'] == 'SynScattered' and hl['fit'] is None
    assert all(hl[k] is None for k in ds.HEADLINE_VALUES) and ds.night_row(only, 'x.json')['headline_r_diff_60MHz_m'] is None
    assert t['D1km'] / m2 <= x['D1km_60MHz_vertical_upper_rad2'] < 3 * t['D1km'] / m2, (t['D1km'] / m2, x)
    true_r = t['r_diff_60MHz_slant_m'] * m2 ** (1 / t['beta'])
    assert 0.4 * true_r < x['r_diff_60MHz_lower_m'] <= true_r and hl['r_diff_60MHz_extrapolated'] is True, (true_r, x)
    assert abs(x['r_diff_73MHz_lower_m'] / x['r_diff_60MHz_lower_m'] - 73 / 60) < 1e-9 and x['r_diff_of_the_hour_confidence'] == 0.95
    # the bound: the smallest over the subbands, each D(1 km) as measured, no floor taken off, raised by 1.645 widened errors
    assert set(e['by_subband']) == {b for b in FEW_BANDS if band_channels(b).min() > 40e6} and x['subband'] not in SCATTERED
    for b, v in e['by_subband'].items():
        p = next(p for p in s['subbands'] if p['band'] == b)
        assert abs(v['D1km_60MHz_vertical_with_noise_rad2'] * m2 / p['D1km_scaled_60MHz_rad2'] - 1) < 1e-9 and v['read_at_m'] == 1000.0
        up = v['D1km_60MHz_vertical_with_noise_rad2'] * math.exp(1.645 * v['ln_err_widened_jackknife'])
        assert v['ln_err_widened_jackknife'] > 0 and abs(v['D1km_60MHz_vertical_upper_rad2'] / up - 1) < 1e-9
        assert v['D1km_60MHz_vertical_upper_rad2'] >= x['D1km_60MHz_vertical_upper_rad2'] == e['by_subband'][x['subband']]['D1km_60MHz_vertical_upper_rad2']
    # in words and in the table: the columns of the limit hold it, those of the measured values stay empty
    assert ds.headline_text(only).startswith(f'lower limit: r_diff(60 MHz) at least {x["r_diff_60MHz_lower_m"]:,.0f} m toward SynScattered '
                                             '(extrapolated: longer than the array, 2.4 km); no measurement: data problem')
    row = ds.night_row(only, 'x.json')
    assert set(row) <= set(ds.NIGHT_COLUMNS) and row['lower_limit_r_diff_60MHz_lower_m'] == x['r_diff_60MHz_lower_m']
    assert row['lower_limit_source'] == 'SynScattered' and row['headline_r_diff_60MHz_extrapolated'] is True
    q = ds.source_rows(only)[0]
    assert set(q) <= set(ds.SOURCE_COLUMNS) and q['limit_r_diff_60MHz_lower_m'] == x['r_diff_60MHz_lower_m'] and q['limit_subband'] == x['subband']
    # an hour with a value: no limit in the headline, one per source all the same
    m, row = rec['headline'], ds.night_row(rec, 'x.json')
    assert m['lower_limit'] is None and m['r_diff_60MHz_extrapolated'] is (m['r_diff_60MHz_m'] > 2400.0) is True and 'lower_limit_source' not in row
    assert all(y['limit_above_40MHz']['r_diff_60MHz_lower_m'] > 0 for y in rec['sources'])
    # the outer antennas off the air: read at the longest baselines, times (1 km / their length)^2, still on the right side
    enu = positions()[1]
    inner = np.hypot(*(enu[:, :2] - np.median(enu[:, :2], axis=0)).T) < 330.0
    cut = [dict(r, arrays=dict(r['arrays'], phasor=np.where(inner[None, :, None], r['arrays']['phasor'], 0))) for r in _only(red, ['SynScattered'])]
    y = ds.analyze_hour(cut)
    z = y['headline']['lower_limit']
    assert y['headline']['no_value_status'] == 'no measurement: data problem' and 400 < z['read_at_m'] < 700, z
    assert t['D1km'] / m2 <= z['D1km_60MHz_vertical_upper_rad2'] and z['r_diff_60MHz_lower_m'] <= true_r, (z, true_r)
    REPORT.append(f'an hour without a value: "{ds.headline_text(only)}"; true r_diff {true_r:,.0f} m; with the inner antennas alone at '
                  f'least {z["r_diff_60MHz_lower_m"]:,.0f} m, read at {z["read_at_m"]:.0f} m')


def _limit_by_hand(noise, amp=0.3, solved=60, el=60.0, bands=('59MHz',), out=(), step_s=60.0, blocks=6, xy=None, call=None):
    """ds._lower_limit for an hour of 60 snapshots, step_s apart, in `blocks` equal 10-minute blocks: a wave across the array of
    amplitude amp (rad) plus white noise (rad, one number per subband); each subband solved in its first `solved` snapshots
    but, as a subband with fewer images than the others says of itself, in 100% of its own.  xy: the XX - YY noise values."""
    enu = positions()[1]
    r, _ = ds.pair_geometry(enu)
    rng, n, A = np.random.default_rng(5), 60, len(enu)
    wave = amp * np.sin(enu[:, :1] * 2 * np.pi / 40e3 + np.linspace(0, 12, n)[None])
    solved = np.broadcast_to(solved, len(bands))
    sub = [dict(band=b, freq_min_hz=float(band_channels(b).min()), nu=float(band_channels(b).mean()), solved_fraction=1.0,
                solved=np.arange(n) < k) for b, k in zip(bands, solved)]
    x = np.array([np.angle(np.exp(1j * (wave + v * rng.standard_normal((A, n))))) for v in noise])
    x[:, list(out)] = np.nan
    for i, k in enumerate(solved):
        x[i, :, k:] = np.nan
    x -= np.nanmean(x, axis=2, keepdims=True)
    args = (sub, [dict(xy_implied_floor_rad2=v) for v in (xy or [v ** 2 for v in noise])], x, r, np.arange(n) * blocks // n, 1.0,
            np.full(n, el), np.arange(n) < max(solved), np.arange(n) * step_s)
    return (call or ds._lower_limit)(*args)


def test_the_rules_of_the_lower_limit():
    """On hand-made input: noise only raises the bound; phases that wrap or are noise give no limit; the hour's source is the one with the
    least noise of its own at 30 deg or higher, not the one with the largest limit; no source, no limit, and the old status."""
    limit = _limit_by_hand
    A = len(positions()[1])
    quiet, loud = limit([0.001]), limit([0.15])
    assert loud['D1km_60MHz_vertical_upper_rad2'] > 2 * quiet['D1km_60MHz_vertical_upper_rad2'], (quiet, loud)
    assert loud['r_diff_60MHz_lower_m'] < quiet['r_diff_60MHz_lower_m'] and loud['noise_60MHz_vertical_rad2'] > quiet['noise_60MHz_vertical_rad2']
    none = limit([3.0])                                                          # phases that are nothing but noise: D about 3 rad^2
    assert none['subbands'] == [] and 'phases wrap, or are noise' in none['refused']['59MHz'] and 'r_diff_60MHz_lower_m' not in none, none
    assert limit([0.01], out=range(A))['refused'] == {'59MHz': 'no structure function'}
    two = limit([0.3, 0.001], bands=('59MHz', '69MHz'))                          # one bad subband does not spoil the limit
    assert two['subband'] == '69MHz' and two['subbands'] == ['59MHz', '69MHz'], two
    assert limit([0.01], bands=('36MHz',))['refused'] == {} and limit([0.01], bands=('36MHz',))['reasons'], 'below 40 MHz'
    # from the bound to the scale
    x = ds._limit_scales(0.01)
    assert abs(x['r_diff_60MHz_lower_m'] - 10e3) < 1e-6 and abs(x['r_diff_46MHz_lower_m'] - 46e3 / 6) < 1e-6, x
    x = ds._limit_scales(1.4)
    assert x['r_diff_60MHz_lower_m'] is None and 1000 < x['r_diff_73MHz_lower_m'] < 1100
    assert [ds.extrapolated(v) for v in (None, float('nan'), 2400.0, 2401.0)] == [None, None, False, True]
    # which source speaks for the hour

    def src(name, r60, noise, el):
        return {'source': name, 'limit_above_40MHz': dict(dict.fromkeys(ds.LIMIT_VALUES), r_diff_60MHz_lower_m=r60, noise_60MHz_vertical_rad2=noise,
                                                          elevation_mean_deg=el)}
    high, calm, low = src('High', 5e3, 0.01, 70.0), src('Calm', 20e3, 0.05, 50.0), src('Low', 9e3, 0.001, 29.0)
    assert ds._hour_limit([calm, high, low])[0]['source'] == 'High' and ds._hour_limit([calm, low])[0]['source'] == 'Calm'
    for x in ([low], []):
        assert ds._hour_limit(x) == (None, 'no source solved above 40 MHz at a mean elevation of 30 deg or higher')
    # never solved: an entry with the reason, and the hour keeps the older status
    rec = Hour(['59MHz', '69MHz', '78MHz'], [dict(name='SynOff', screen=dict(beta=1.7, r_diff60_m=10e3, seed=41))], seed=7).record(
        extra_unsolved={b: {'SynOff': np.arange(N_SNAP)} for b in ('59MHz', '69MHz', '78MHz')})
    assert rec['status'] == rec['headline']['no_value_status'] == 'no measurement' and rec['headline']['lower_limit'] is None, rec['status_text']
    assert rec['headline']['r_diff_60MHz_extrapolated'] is None and rec['sources'][0]['limit_above_40MHz']['reasons'] == ['never solved in this hour']


def test_the_hours_source_is_chosen_before_its_limit():
    """The least noisy source speaks for the hour even when it allows no limit: the hour then has none, and the reason names the
    source and what stood in the way (LST 00h 2026-11-03: Cas A, phases that wrap, was passed over for the noisier Cyg A).  A
    source without a value of its noise cannot be compared, and is named wherever the hour is described."""
    calm = dict(source='Calm', limit_above_40MHz=_limit_by_hand([0.05]))
    wild = dict(source='Wild', limit_above_40MHz=_limit_by_hand([3.0, 3.0], bands=('59MHz', '69MHz'), xy=[1e-4, 1e-4]))
    e = wild['limit_above_40MHz']
    assert e['subbands'] == [] and 0 < e['noise_60MHz_vertical_rad2'] < calm['limit_above_40MHz']['noise_60MHz_vertical_rad2'], e
    assert ds._hour_limit([calm])[0]['source'] == 'Calm' and ds._hour_limit([calm])[1] is None
    x, why = ds._hour_limit([calm, wild])
    assert x is None and why.startswith('Wild, the least noisy source at 30 deg or higher, gives none (59MHz: D(1000 m) is '), why
    assert 'phases wrap' in why and '69MHz' in why, why
    # the hour: the older status, no limit anywhere, and the reason in its text and its table
    only = quiet_hour()[2]['few']
    s = only['sources'][0]
    wild = dict(s, source='Wild', limit_above_40MHz=dict(e, noise_60MHz_vertical_rad2=0.5 * s['limit_above_40MHz']['noise_60MHz_vertical_rad2']))
    fits = [only[f'combined_{k}above_40MHz'] for k in ('', 'censored_', 'good_')]
    hl = ds._headline([s, wild], *fits)
    assert hl['status'] == hl['no_value_status'] == 'no measurement: data problem' and hl['lower_limit'] is None and hl['r_diff_60MHz_extrapolated'] is None
    rec = dict(only, headline=hl, status=hl['status'])
    rec['status_text'] = ds.headline_text(rec)
    assert '; no lower limit: Wild, the least noisy source at 30 deg or higher, gives none (59MHz: ' in rec['status_text'], rec['status_text']
    row = ds.night_row(rec, 'x.json')
    assert row['headline_no_limit_reason'] == hl['no_limit_reason'] and 'lower_limit_source' not in row and set(row) <= set(ds.NIGHT_COLUMNS)
    assert ds._headline([s], *fits)['status'] == 'lower limit'
    # no value of the noise: not compared, and said so - with a limit from another source, and without one
    nan = float('nan')
    part = _limit_by_hand([0.01, 0.01], bands=('59MHz', '69MHz'), xy=[nan, 4e-4])
    assert part['noise_missing_subbands'] == ['59MHz'] and part['noise_60MHz_vertical_rad2'] > 0, part
    mute = dict(source='Mute', limit_above_40MHz=_limit_by_hand([0.01], xy=[nan]))
    y = mute['limit_above_40MHz']
    assert y['noise_60MHz_vertical_rad2'] is None and y['noise_missing_subbands'] == ['59MHz'] and y['r_diff_60MHz_lower_m'] > 0
    x, why = ds._hour_limit([mute, calm])
    assert x['source'] == 'Calm' and x['sources_without_noise_value'] == ['Mute'] and why is None
    assert ds._hour_limit([mute]) == (None, 'not compared, as they have no XX - YY noise value: Mute')
    hl = dict(only['headline'], lower_limit=dict(only['headline']['lower_limit'], sources_without_noise_value=['Mute']))
    assert ds.headline_text(dict(only, headline=hl)).endswith('; not compared, no XX - YY noise value: Mute')


def test_a_limit_needs_enough_of_the_hour():
    """A subband counts by its share of the HOUR's snapshots, not of its own images (LST 03h 2026-11-03: 86 images at 73 MHz
    against 357 elsewhere), and by the minutes it has: LIMIT_MIN_MINUTES, the shortest span that the calibration found to hold."""
    two = dict(noise=[0.05, 0.001], bands=('69MHz', '73MHz'))
    assert _limit_by_hand(**two)['subband'] == '73MHz'
    x = _limit_by_hand(solved=(60, 40), **two)                     # 73 MHz has 40 of the hour's 60 images (40 minutes), all solved
    assert x['subbands'] == ['69MHz'] and x['refused'] == {'73MHz': "solved in 67% of the hour's snapshots"}, x
    assert _limit_by_hand([0.01], solved=54)['subbands'] and not _limit_by_hand([0.01], solved=53)['subbands']           # 90%, 88%
    n = ds.LIMIT_MIN_MINUTES
    x = _limit_by_hand([0.01], step_s=n + 0.01)                                  # 60 snapshots: that many minutes
    assert x['subbands'] and abs(x['minutes_used'] - n) < 0.1, x
    assert _limit_by_hand([0.01], step_s=60.0)['minutes_used'] == 60.0 and 'minutes_used' in ds.LIMIT_VALUES
    x = _limit_by_hand([0.01], step_s=n - 1.0)
    assert x['refused'] == {'59MHz': f'{n - 1:.0f} minutes of snapshots, fewer than {n:g}'} and x['reasons'] == [f'59MHz: {x["refused"]["59MHz"]}'], x
    assert 'r_diff_60MHz_lower_m' not in x and x['noise_60MHz_vertical_rad2'] > 0
    assert _limit_by_hand([0.01], step_s=100.0 / 60, blocks=2)['subbands'] == [], '100 s across the edge of two blocks'


def test_the_error_of_the_lower_limit():
    """The bound is D(1 km) with its noise times exp(1.645 x 1.16 x the delete-one jackknife error of ln D(1 km) over the 10-minute
    blocks), the numbers written out here; one block has no error, not an error of zero.  A bound above LIMIT_MAX_BOUND_RAD2
    gives no limit."""
    def by_hand(sub, per, x, r, block, m2, el, used, grid):
        m = np.isfinite(x[0])
        v = np.log([ds._bound_at_1km(x[0], m & (block != k)[None], r)[0] for k in range(6)])
        return ds._bound_at_1km(x[0], m, r)[0] * (sub[0]['nu'] / 60e6) ** 2, math.sqrt(5 / 6 * np.sum((v - v.mean()) ** 2))
    d, err = _limit_by_hand([0.05], call=by_hand)
    x = _limit_by_hand([0.05])
    assert err > 0.02 and abs(x['ln_err_widened_jackknife'] / (1.16 * err) - 1) < 1e-9, (err, x)
    assert abs(x['D1km_60MHz_vertical_upper_rad2'] / (d * math.exp(1.645 * 1.16 * err)) - 1) < 1e-9, (d, err, x)
    old = ds.LIMIT_MIN_MINUTES
    ds.LIMIT_MIN_MINUTES = 0.0                                                   # (the minimum span refuses a single block first)
    try:
        assert _limit_by_hand([0.05], blocks=2)['subbands'] == ['59MHz']
        one = _limit_by_hand([0.05], blocks=1)
    finally:
        ds.LIMIT_MIN_MINUTES = old
    assert one['refused'] == {'59MHz': 'jackknife error undefined'} and 'r_diff_60MHz_lower_m' not in one, one
    most = ds.LIMIT_MAX_BOUND_RAD2
    got = [_limit_by_hand([v], bands=('82MHz',)) for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)]        # (at 82 MHz D is half that at 60 MHz)
    bounds = [v['by_subband']['82MHz']['D1km_60MHz_vertical_upper_rad2'] for v in got]
    assert min(bounds) < most < max(bounds) and all(('r_diff_60MHz_lower_m' in v) == (b <= most) for v, b in zip(got, bounds)), bounds
    assert got[-1]['reasons'][0].startswith('the smallest bound on D(1 km), ') and got[-1]['reasons'][0].endswith('where there is no limit'), got[-1]


def test_the_scales_of_the_tables_are_marked_extrapolated():
    """Every diffractive scale of the headline and of the source and night tables has a mark beside it: longer than the array (2.4 km), or
    not.  Each mark is of the scale at its own frequency."""
    h, red, recs = quiet_hour()
    rec = recs['SynQuiet', 'SynScattered', 'SynGood']
    q = next(r for r in ds.source_rows(rec) if r['source'] == 'SynGood')
    assert q['r_diff_60MHz_vertical_m'] > 2400 and q['limit_r_diff_60MHz_lower_m'] > 2400
    for k in ('r_diff_60MHz_vertical', 'r_diff_60MHz_vertical_above40MHz', 'limit_r_diff_60MHz_lower', 'r_diff_73MHz_vertical'):
        assert q[k + '_extrapolated'] is True, k
    assert set(q) <= set(ds.SOURCE_COLUMNS) and q['r_diff_60MHz_vertical_censored_extrapolated'] is None
    scales = [k for k in ds.SOURCE_COLUMNS + ds.NIGHT_COLUMNS if 'r_diff_' in k and k.endswith('_m') and '_err_' not in k]
    marks = [k.replace('_lower_m', '_m') if k.startswith(('headline_', 'lower_limit_')) else k for k in scales]
    marks = {k.replace('lower_limit_r_diff', 'headline_r_diff')[:-1] + 'extrapolated' for k in marks}
    assert marks <= set(ds.SOURCE_COLUMNS + ds.NIGHT_COLUMNS), marks - set(ds.SOURCE_COLUMNS + ds.NIGHT_COLUMNS)
    out = tempfile.mkdtemp(dir=_SCRATCH)
    row = ds.night_row(dict(rec), 'x.json')
    import csv

    def tabled(r):
        orig = ds.night_row
        ds.night_row = lambda *a, r=r: r
        try:
            dst = ds.write_night_table(out, DATE, [], [out], log=lambda *a: None, records={'x.json': rec})
        finally:
            ds.night_row = orig
        with open(dst) as f:
            return next(csv.DictReader(x for x in f if not x.startswith('#')))
    for r, want in ((dict(row), 'true'), (dict(row, r_diff_60MHz_m=2300.0, r_diff_60MHz_above40MHz_m=2300.0), 'false')):
        got = tabled(r)
        assert got['r_diff_60MHz_extrapolated'] == got['r_diff_60MHz_above40MHz_extrapolated'] == want, got
        assert got['r_diff_60MHz_window6h_extrapolated'] == '', got
    # scales that grow as the frequency f, r60 x f / 60 MHz, on both sides of 2.4 km: which of 23, 46, 60 and 73 MHz are longer
    import copy
    import re

    def at(k, r60):
        return r60 * int(re.search(r'r_diff_(\d+)MHz', k).group(1)) / 60

    def put(d, columns, r60):
        d.update({k: at(k, r60) for k in columns if 'r_diff_' in k and k.endswith('_m') and '_err_' not in k})
    none = dict(rec['combined_above_40MHz'], n_sources=0, sources=[])
    for r60, longer in ((1900.0, ()), (2100.0, (73,)), (2500.0, (60, 73)), (4000.0, (46, 60, 73)), (7000.0, (23, 46, 60, 73))):
        want = {f'r_diff_{f}MHz_extrapolated': f in longer for f in (23, 46, 60, 73)}
        assert {k: at(k, r60) > 2400 for k in want} == want
        changed, value = copy.deepcopy(rec), dict(rec['combined_above_40MHz'])
        put(value, ds.HEADLINE_VALUES, r60)
        for s in changed['sources']:
            for d in (s, s['above_40MHz'], s['censored_above_40MHz'], s['good_above_40MHz']):
                put(d, ds.SOURCE_COLUMNS, r60)
            put(s['limit_above_40MHz'], ds.LIMIT_VALUES, r60)
        h = ds._headline(changed['sources'], value, none, none)
        assert h['status'] == 'measured' and {k: h[k] for k in want} == want, ('marks of the headline value', r60, {k: h[k] for k in want})
        h = ds._headline(changed['sources'], none, none, none)
        assert h['status'] == ds.LOWER_LIMIT and {k: h[k] for k in want} == want, ('marks of the headline limit', r60, {k: h[k] for k in want})
        for q in ds.source_rows(changed):
            wrong = {k: v for k, v in q.items() if k.endswith('_extrapolated') and v is not (at(k, r60) > 2400)}
            assert len([k for k in q if k.endswith('_extrapolated')]) >= 20 and not wrong, ('marks of the source table', r60, wrong)
        put(row, [k for k in ds.NIGHT_COLUMNS if k.startswith('r_diff_')], r60)
        marks = {k: v for k, v in tabled(dict(row)).items() if k.startswith('r_diff_') and k.endswith('_extrapolated')}      # (the headline's: above)
        wrong = {k: v for k, v in marks.items() if v != str(at(k, r60) > 2400).lower()}
        assert len(marks) >= 12 and not wrong, ('marks of the night table', r60, wrong)


def test_the_limit_calibration():
    """The stated share is that of the limit on the hour's own r_diff, and it holds with synthetic noise and with the noise of real hours, at
    every D(1 km) tested.  The bound on D(1 km) carries no such share for the expected value of the turbulence, of which an
    hour is one sample; how often it held is recorded, and quoted by the email.  The two rules are the ones the test found: the
    shortest span at which the limit holds, and the largest bound tested."""
    import hashlib
    with open(os.path.join(ROOT, ds.LIMIT_CALIBRATION['file']), 'rb') as f:
        raw = f.read()
    cal = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == ds.LIMIT_CALIBRATION['sha256'] and cal['calibration'] == ds.LIMIT_CALIBRATION['id']
    assert cal['confidence'] == ds.LIMIT_CONFIDENCE == 0.95 and cal['step_version'].split()[0] == ds.STEP_VERSION.split()[0]
    assert cal['rules'] == {k: getattr(ds, k) for k in ('LIMIT_MIN_MINUTES', 'LIMIT_MAX_BOUND_RAD2', 'LIMIT_MAX_D_RAD2', 'MIN_SOLVED_FRACTION')}
    r = cal['results']
    found = ds.LIMIT_CALIBRATION['found']
    for k in ('synthetic_noise', 'noise_of_real_hours'):
        v = r[k]
        assert v['with_a_limit'] > 1000 and min(v['holds_D1km_of_the_hour'], v['holds_r_diff_of_the_hour']) >= ds.LIMIT_CONFIDENCE, v
        assert '{:.1f}% and {:.1f}% of {:,} hours'.format(100 * v['holds_D1km_of_the_hour'], 100 * v['holds_D1km_of_the_screen'], v['with_a_limit']) in found, (k, v, found)
        assert v['bound_max_rad2'] <= ds.LIMIT_MAX_BOUND_RAD2 and all(
            x['holds_r_diff_of_the_hour'] >= 0.95 for x in r[k + '_by_D1km'].values() if x['with_a_limit'] > 50), k
    spans = {int(n): min(x['holds_r_diff_of_the_hour'] for x in v['by_D1km'].values()) for n, v in r['short_hours_by_minutes'].items()}
    assert ds.LIMIT_MIN_MINUTES == r['short_hours_shortest_that_holds_minutes'] == min(n for n, share in spans.items() if share >= 0.95), spans
    held, by = ds.LIMIT_CALIBRATION['held_expected_D1km'], r['noise_of_real_hours_by_D1km']
    assert abs(held['all'] - r['noise_of_real_hours']['holds_D1km_of_the_screen']) < 0.005
    assert abs(held['at_0.1_to_0.5_rad2'] - min(by[k]['holds_D1km_of_the_screen'] for k in ('0.1', '0.3', '0.5'))) < 0.005, held
    assert abs(held['hours_of_30_minutes'] - r['short_hours_by_minutes']['30']['all']['holds_D1km_of_the_screen']) < 0.005, held
    assert quiet_hour()[2]['few']['settings']['LIMIT_CALIBRATION'] == ds.LIMIT_CALIBRATION


def test_the_low_band_excess_ratio():
    """Design 3.4.  The structure function at the baseline bin nearest 100 m of each subband, scaled to 60 MHz by (nu/60 MHz)^2:
    the median over 18-32 MHz over the median over 36-50 MHz, with the number of subbands of each - on hand-made curves
    with a known answer, then on the synthetic hour, where a dispersive source gives 1 within its noise and 23 MHz noise
    raises it."""
    def entry(band, scaled, r=(60.0, 95.0, 130.0), extra=1.0):
        f = float(band_channels(band).mean())
        D = scaled * (60e6 / f) ** 2                                  # the value the 95 m bin must give; the others are far off
        return dict(band=band, freq_mean_hz=f, curve=[dict(r_med=x, D=D * (extra if x == 95.0 else 50.0)) for x in r])
    low, ref = {'18MHz': 9.0, '23MHz': 4.0, '27MHz': 6.0, '32MHz': 2.0}, {'36MHz': 1.0, '41MHz': 3.0, '46MHz': 2.0, '50MHz': 7.0}
    per = [entry(b, v) for b, v in {**low, **ref}.items()] + [entry(b, 1e3) for b in ('55MHz', '82MHz')]       # not in the ratio
    x = ds._low_band_excess(per)
    assert abs(x['ratio'] - 5.0 / 2.5) < 1e-12 and (x['n_low_subbands'], x['n_reference_subbands']) == (4, 4), x
    assert abs(x['low_median_60MHz_rad2'] - 5.0) < 1e-12 and abs(x['reference_median_60MHz_rad2'] - 2.5) < 1e-12
    assert set(x['baseline_m_by_subband'].values()) == {95.0} and sorted(x['D_60MHz_rad2_by_subband']) == sorted({**low, **ref})
    # a missing subband, an empty curve and a curve with an undefined bin nearest 100 m (the next bin is taken): counted
    per2 = [p for p in per if p['band'] not in ('18MHz', '36MHz')]
    next(p for p in per2 if p['band'] == '50MHz')['curve'] = []
    e27 = next(p for p in per2 if p['band'] == '27MHz')
    e27['curve'][1]['D'] = float('nan')                               # 95 m undefined: 130 m is the next nearest (50 times the value)
    x = ds._low_band_excess(per2)
    assert (x['n_low_subbands'], x['n_reference_subbands']) == (3, 2) and x['baseline_m_by_subband']['27MHz'] == 130.0, x
    assert abs(x['ratio'] - 4.0 / 2.5) < 1e-12, x                     # low 4, 300, 2: median 4; reference 3, 2: median 2.5
    for keep in (low, ref):                                           # one side empty: no ratio, and the counts say why
        x = ds._low_band_excess([p for p in per if p['band'] in keep])
        assert math.isnan(x['ratio']) and 0 in (x['n_low_subbands'], x['n_reference_subbands']), x
    # the synthetic hour: SynQuiet's screen alone at 23 and 36-50 MHz; SynScattered has extra noise at 23 MHz
    h, _, recs = quiet_hour()
    rec = recs['SynQuiet', 'SynScattered']
    q, w = (_src(rec, n)['low_band_excess'] for n in ('SynQuiet', 'SynScattered'))
    assert (q['n_low_subbands'], q['n_reference_subbands']) == (1, 3) and abs(q['ratio'] - 1) <= 0.12 and w['ratio'] > 3, (q, w)
    # the hour's: the headline's first source, with its elevation and Jupiter's; none without a headline source
    x = rec['low_band_excess']
    assert x['source'] == 'SynQuiet' and x['ratio'] == q['ratio'] and abs(x['source_elevation_deg'] - 58.5) < 0.2, x
    assert x['jupiter_elevation_deg'] == rec['jupiter_elevation_deg']
    all3 = recs['SynQuiet', 'SynScattered', 'SynGood']
    assert all3['sources'][0]['source'] == 'SynQuiet' and all3['headline']['sources'] == ['SynGood']
    assert all3['low_band_excess']['source'] == 'SynGood' and all3['low_band_excess']['ratio'] == _src(all3, 'SynGood')['low_band_excess']['ratio']
    none = recs['few']['low_band_excess']
    assert none['source'] is None and 'ratio' not in none and 'no source' in none['reason'] and np.isfinite(none['jupiter_elevation_deg'])
    nr, rows = ds.night_row(rec, 'x.json'), {r['source']: r for r in ds.source_rows(rec)}
    assert nr['low_band_excess_source'] == 'SynQuiet' and nr['low_band_excess_ratio'] == q['ratio']
    assert (nr['low_band_excess_n_low_subbands'], nr['low_band_excess_n_reference_subbands']) == (1, 3)
    assert nr['low_band_excess_source_elevation_deg'] == x['source_elevation_deg'] and nr['jupiter_elevation_deg'] == rec['jupiter_elevation_deg']
    assert rows['SynScattered']['low_band_excess_ratio'] == w['ratio'] and rows['SynScattered']['jupiter_elevation_deg'] == nr['jupiter_elevation_deg']
    assert abs(rows['SynQuiet']['elevation_mean_deg'] - 58.5) < 0.2
    REPORT.append(f'low-band excess ratio (23 MHz over 36-50 MHz at the bin nearest 100 m): {q["ratio"]:.2f} for a dispersive '
                  f'source, {w["ratio"]:.1f} with extra noise at 23 MHz')


def test_jupiter_elevation_without_the_network():
    """The elevation of Jupiter at the hour's middle: the value exopipe/phase1/jupiter_flag_qa.py computes (its own way, checked
    against the images), at three dates of which one is later than the Earth-orientation table astropy carries; with every
    download made to fail; and astropy's settings left as they were."""
    from astropy.time import Time
    from astropy.utils import iers
    from exopipe.common.pipeline_config import OVRO_LOC
    from exopipe.phase1 import jupiter_flag_qa as J
    times = [(times_mjd_s()[0] + times_mjd_s()[-1]) / 2] + [Time(x, scale='utc').mjd * 86400.0 for x in ('2024-12-18T12:00:00', '2026-12-13T20:00:00')]
    with iers.conf.set_temp('auto_download', False), iers.conf.set_temp('iers_degraded_accuracy', 'warn'):
        want = [J.jupiter_direction(Time(t / 86400.0, format='mjd', scale='utc', location=OVRO_LOC), OVRO_LOC)[1] for t in times]

    tried = []

    def no_network(*a, **k):                                         # astropy turns a failed download into a warning
        tried.append(a)
        raise OSError('no network')
    real, before = iers.iers.download_file, iers.conf.auto_download
    iers.iers.download_file = no_network
    try:
        got = [ds.jupiter_elevation_deg(t) for t in times]
    finally:
        iers.iers.download_file = real
    assert not tried and max(abs(a - b) for a, b in zip(got, want)) < 0.01 and iers.conf.auto_download == before, (tried, got, want)
    assert abs(quiet_hour()[2]['few']['jupiter_elevation_deg'] - got[0]) < 0.05
    REPORT.append(f'Jupiter elevation at the middle of LST 03h, 2024-12-22: {got[0]:.2f} deg, as jupiter_flag_qa gives it '
                  f'({want[0]:.2f} deg); no download tried')


def test_the_plot_and_the_fit_command_quote_the_headline_first():
    """The plot's title has the headline first (its status with the subbands left out, then its values) and the fit over all
    subbands on its last line; the left panel shows the refit's fit.  An hour without a value is drawn too."""
    from matplotlib.figure import Figure
    recs = quiet_hour()[2]
    titles, left, real, save = [], [], Figure.suptitle, Figure.savefig

    def spy(self, t, *a, **k):
        titles.append(t)
        return real(self, t, *a, **k)

    def saved(self, *a, **k):                                        # the left panel of each source: its title and its legend
        left.append([(x.get_title(loc='left').replace('\n', ' '), [t.get_text() for t in x.get_legend().get_texts()])
                     for x in self.axes[::3]])
        return save(self, *a, **k)
    Figure.suptitle, Figure.savefig = spy, saved
    try:
        for i, names in enumerate((('SynQuiet', 'SynScattered'), 'few', ('SynQuiet', 'SynScattered', 'SynGood'))):
            png = os.path.join(_SCRATCH, f'headline_{i}.png')
            ds.plot_hour(recs[names], png)
            assert os.path.getsize(png) > 20000, png
    finally:
        Figure.suptitle, Figure.savefig = real, save
    quiet = recs['SynQuiet', 'SynScattered']['sources'][0]['censored_above_40MHz']
    assert [x[0][0] for x in left] == ['SynQuiet: admitted without 78MHz, 82MHz',
                                       left[1][0][0], 'SynQuiet: admitted without 78MHz, 82MHz, not in the headline'], left
    assert left[1][0][0].startswith('SynScattered: not admitted above 40 MHz: ') and left[2][2][0] == 'SynGood: admitted', left
    for panel in (left[0][0], left[2][0]):                            # the refit's own fit, from its own subbands
        assert any(f'fit: beta {quiet["beta"]:.2f}' in t for t in panel[1]) and any(
            f'{len(QUIET_USED)} subbands above 40 MHz' in t for t in panel[1]), panel
    q, b, g = (' '.join(t.split('\n')[:-1]) for t in titles)
    last = [t.split('\n')[-1] for t in titles]
    hq, hg = recs['SynQuiet', 'SynScattered']['headline'], recs['SynQuiet', 'SynScattered', 'SynGood']['headline']
    assert 'above 40 MHz: measured, highest subbands below the noise floor (subbands above 40 MHz: SynQuiet 7, left out 78MHz, 82MHz)' in q, q
    assert f'{hq["D1km_60MHz_vertical_rad2"]:.2e} rad' in q and f'beta = {hq["beta"]:.2f}' in q, q
    assert last[0] == last[1] == 'all subbands: no measurement', last
    assert 'above 40 MHz: lower limit: r_diff(60 MHz) at least ' in b and 'beta' not in b, b
    assert 'no measurement: data problem (failing: SynScattered: 59MHz, 82MHz)' in b, b
    assert 'above 40 MHz: measured (subbands above 40 MHz: SynGood 9)' in g and f'{hg["D1km_60MHz_vertical_rad2"]:.2e} rad' in g and 'left out' not in g, g
    c = recs['SynQuiet', 'SynScattered', 'SynGood']['combined']
    assert last[2].startswith('all subbands: measured; ') and f'{c["D1km_60MHz_vertical_rad2"]:.2e} rad' in last[2], last[2]
    # the 'fit' command prints the headline before the values of the fit over all subbands, and those stay that fit's own
    import contextlib
    printed = {}
    real_fit = ds.fit_hour
    for names in (('SynQuiet', 'SynScattered'), ('SynQuiet', 'SynScattered', 'SynGood')):
        ds.fit_hour = lambda *a, **k: (recs[names], {'record': 'x.json'})
        text = io.StringIO()
        try:
            with contextlib.redirect_stdout(text):
                assert ds.main(['fit', 'x.npz', '--out', _SCRATCH, '--no-exclusions']) == 0
        finally:
            ds.fit_hour = real_fit
        printed[names] = json.loads(text.getvalue())
    p = printed['SynQuiet', 'SynScattered']
    assert list(p)[:3] == ['status', 'status_text', 'headline'] and p['status_all_subbands'] == 'no measurement' and p['beta'] is None, p
    assert p['status'] == hq['status'] and p['status_text'] == recs['SynQuiet', 'SynScattered']['status_text'] and p['headline']['beta'] == hq['beta'] and p['headline']['subbands_left_out'] == {
        'SynQuiet': QUIET_LEFT_OUT}, p['headline']
    p = printed['SynQuiet', 'SynScattered', 'SynGood']
    assert p['status'] == p['status_all_subbands'] == 'measured' and p['headline']['beta'] == hg['beta'] and p['beta'] == c['beta'] != hg['beta'], p
    REPORT.append(f'plot title: "{titles[0]}"')


def test_the_reduction_keeps_each_hour_mean():
    """reduce_gains keeps the hour mean it takes off (hour_mean_phasor, reduced schema 2): with one channel, the stored
    phasors turned back by the hour mean's direction average to that hour mean; a flagged antenna's is zero."""
    rng = np.random.default_rng(5)
    _, enu = positions()
    A, T = enu.shape[0], 60
    tec = screen_tec(enu, times_mjd_s(T), screen_modes(beta=1.89, r_diff60_m=20e3, seed=3))
    solved = np.ones(T, bool)
    solved[7] = False
    g = make_gains(tec, band_channels('50MHz', 1), rng, rng.uniform(-np.pi, np.pi, (A, 1)), flagged=[3], unsolved=[7], noise=0.01)
    red = ds.reduce_gains(g[None], solved[None])
    hm, ph = red['hour_mean_phasor'][0, 0], red['phasor'][0]
    assert red['hour_mean_phasor'].shape == (1, 1, A) and red['hour_mean_phasor'].dtype == np.complex64
    live = np.arange(A) != 3
    assert hm[3] == 0 and np.all(np.abs(hm[live]) > 0.5) and np.all(np.abs(hm) <= 1 + 1e-6)
    back = (ph * (hm / np.where(np.abs(hm) > 0, np.abs(hm), 1.0))[:, None])[:, solved].mean(axis=1)
    assert np.max(np.abs(back - hm)) < 1e-6, np.max(np.abs(back - hm))
    assert ds.REDUCED_SCHEMA == 2 and ds.REDUCED_SCHEMAS_READ == (1, 2)


def night_six():
    """Six contiguous hours of one screen with a 3,000 km outer scale (beta 1.89, 150 m/s) and a TEC gradient that swings
    by NIGHT_GRADIENT_MTECU_PER_KM with a 4-hour period: a night whose slow part the hour means carry (their rms about the
    window mean is ~0.4 milli-TECU, as in LST 01h-03h of 2024-12-22)."""
    if 'night' not in _CACHE:
        _CACHE['night'] = Night(BANDS_LOW, dict(beta=1.89, r_diff60_m=20e3, speed_mps=150, dir_deg=60, seed=21, L0_m=3000.0e3),
                                seed=3, gradient_mtecu_per_km=NIGHT_GRADIENT_MTECU_PER_KM)
    return _CACHE['night']


def _copy_inputs(inputs):
    return [dict(h, subbands={b: dict(x) for b, x in h['subbands'].items()},
                 sources={k: dict(v) for k, v in h['sources'].items()}) for h in inputs]


def test_six_hour_window_recovers_the_window_value():
    """Six hours reduced one by one (each with its own reference and solver phase, one bandpass, a new instrumental delay
    each hour; a screen plus a TEC gradient that swings over the night): the window value from the hour-mean phasors matches
    the true value with each antenna's 6-hour mean subtracted, which the hourly values, with their hour means subtracted,
    fall far short of."""
    n = night_six()
    assert [r['status'] for r in n.records] == ['measured'] * 6
    w = ds.analyze_window(n.inputs)
    assert w['status'] == 'measured' and w['lst_hours'] == NIGHT_LSTS[:6] and w['window'] == 'LST 03h-08h', w['reasons']
    assert w['combined']['sources'] == ['SynNight'] and w['n_snapshots'] == 6 * N_SNAP and w['subbands'] == BANDS_LOW
    assert all(0 < x <= ds.WINDOW_MAX_GAP_S for x in w['gaps_between_hours_s'])
    s, c = w['sources'][0], w['combined']
    tr, th = n.truth(), n.truth(hour_means_removed=True)
    ratio = s['D1km_60MHz_slant_rad2'] / tr['D1km']
    ratio_h = s['D1km_60MHz_slant_hour_means_removed_rad2'] / tr['D1km']
    assert abs(ratio - 1) <= 0.02 and abs(s['beta'] - tr['beta']) <= 0.02, (ratio, s['beta'], tr['beta'])
    assert abs(math.log(s['r_diff_60MHz_slant_m'] / tr['r_diff_60MHz_slant_m'])) <= 0.05
    assert ratio_h <= 0.95 and abs(s['D1km_60MHz_slant_hour_means_removed_rad2'] / th['D1km'] - 1) <= 0.02, ratio_h
    hourly = [_src(r, 'SynNight')['D1km_60MHz_slant_rad2'] for r in n.records]
    assert abs(np.mean(hourly) / th['D1km'] - 1) <= 0.05, (hourly, th['D1km'])
    # the errors: a delete-one-hour jackknife and the formal error; no widening factor is applied (six samples and no
    # calibration), and every key of the jackknife says that it is raw
    assert s['jackknife_blocks'] == c['jackknife_blocks'] == 6 and s['D1km_60MHz_slant_err_jackknife_raw_rad2'] > 0
    assert not [k for k in list(s) + list(c) if 'widened' in k]
    assert not [k for k in list(s) + list(c) if '_err_jackknife' in k and '_err_jackknife_raw' not in k]
    assert all(c[k] > 0 for k in ('D1km_60MHz_vertical_err_jackknife_raw_rad2', 'beta_err_jackknife_raw',
                                  *(f'{q}_err_jackknife_raw_m' for q in ds.SCALES)))
    assert 'raw' in w['jackknife']
    # the window's own admission: the solved fraction over all the window's snapshots, and the dispersive check on each
    # subband's phases about the WINDOW mean (D(1 km) minus the floor positive, falling as nu^-2)
    assert s['admitted'] and s['reasons'] == [] and abs(s['solved_fraction_min'] - n.solved.mean()) < 1e-12
    assert set(s['solved_fraction_by_subband']) == set(BANDS_LOW) and abs(s['alpha'] + 2) <= 0.1, s['alpha']
    assert [x['band'] for x in s['subbands']] == BANDS_LOW and all(x['excess_rad2'] > 0 and x['fit_ok'] for x in s['subbands'])
    per = [x['D1km_scaled_60MHz_rad2'] / tr['D1km'] for x in s['subbands']]
    assert max(abs(v - 1) for v in per) <= 0.1, per                 # each subband alone sees the window's structure
    assert s['hours_admitted_by_the_hourly_fit'] == NIGHT_LSTS[:6] == w['hours_admitted_by_the_hourly_fit']['SynNight']
    assert set(s['hourly_fit'].values()) == {'admitted'}
    # vertical: the window's mean squared slant factor (the source sets through the window)
    m2 = float(np.mean(ds.slant_factor_sq(n.elev[n.solved])))
    assert abs(s['slant_factor_sq_mean'] / m2 - 1) < 1e-9 and abs(c['D1km_60MHz_vertical_rad2'] * m2 / s['D1km_60MHz_slant_rad2'] - 1) < 1e-9
    by = list(s['slant_factor_sq_by_hour'].values())
    assert by == sorted(by) and by[-1] / by[0] > 2
    # each hour's instrumental delay goes to the fit's delay term, not into dT
    hf = s['hour_mean_fit']
    assert abs(hf['delay_rms_ns'] / (NIGHT_DELAY_STEP_NS * math.sqrt(5 / 6)) - 1) <= 0.15, hf['delay_rms_ns']
    assert max(hf['residual_rms_rad_by_subband'].values()) < 1e-3, hf['residual_rms_rad_by_subband']
    # the hour means are large against the hours' own structure (the gradient), and well measured: coherent hour means,
    # the error of an hour-mean dT ~6 times that of dT fitted alone (delay and constant are fitted per hour beside it)
    assert 0.2 < hf['hour_mean_dT_rms_mtecu'] < 0.6 and 4 < hf['hour_mean_dT_error_inflation'] < 8, hf
    assert all(0.99 < v <= 1 + 1e-9 for v in hf['coherence_median_by_subband'].values())
    assert set(hf['mean_phasor_direction_turn_rms_rad_by_subband']) == set(BANDS_LOW)
    # the direction of an hour's mean phasor is not the hour's mean phase when the phase moves by a radian within the hour:
    # exactly the turn that _mean_phasor_direction returns
    x = np.array([[-2.0, -1.0, 0.0, 0.5, 2.5]]) * 3.0                        # milli-TECU about the mean (skewed)
    turn = ds._mean_phasor_direction(x, np.ones(x.shape, bool), np.array([20.0e6, 80.0e6]))
    kk = ds.K_RAD_HZ_PER_TECU * ds.TEC_SCALE
    for c, nu in enumerate((20.0e6, 80.0e6)):
        assert abs(turn[c, 0] - np.angle(np.mean(np.exp(-1j * kk * x[0] / nu)))) < 1e-12
    assert abs(turn[0, 0]) > 0.3 > 10 * abs(turn[1, 0]), turn
    # the bandpass: a phase per antenna and channel that is the same in every hour changes nothing; one that changes in
    # one hour does (what the bandpass-table gate refuses)
    rng = np.random.default_rng(12)
    M = (0.9 * np.exp(1j * rng.normal(0, 0.3, (3, 40, 6)))).astype(complex)
    th_ = np.exp(1j * rng.uniform(-np.pi, np.pi, (3, 40)))
    wgt = [N_SNAP] * 6
    P0 = ds._window_turn(M, wgt)
    assert np.max(np.abs(ds._window_turn(M * th_[:, :, None], wgt) - P0)) < 1e-12
    M2 = M.copy()
    M2[:, :, 2] *= th_
    assert np.max(np.abs(ds._window_turn(M2, wgt) - P0)) > 0.1
    REPORT.append(f'6-hour window (outer scale 3,000 km, beta 1.89, 150 m/s, plus a gradient swinging by '
                  f'{NIGHT_GRADIENT_MTECU_PER_KM} milli-TECU/km; six hours reduced one by one; hour means '
                  f'{hf["hour_mean_dT_rms_mtecu"]:.2f} milli-TECU rms): D(1 km) from the '
                  f'hour-mean phasors / the true 6-hour-window value {ratio:.4f} (beta {s["beta"]:.3f} against {tr["beta"]:.3f}); '
                  f'with the hour means removed {ratio_h:.3f} of it (the six hourly values: mean {np.mean(hourly) / tr["D1km"]:.3f}); '
                  f'errors of D(1 km): formal {s["D1km_60MHz_slant_err_formal_rad2"] / s["D1km_60MHz_slant_rad2"]:.1%}, '
                  f'delete-one-hour jackknife (raw) {s["D1km_60MHz_slant_err_jackknife_raw_rad2"] / s["D1km_60MHz_slant_rad2"]:.1%}; '
                  f'fitted delay steps {hf["delay_rms_ns"]:.3f} ns rms (made with {NIGHT_DELAY_STEP_NS} ns); the window\'s own '
                  f'admission: solved in {s["solved_fraction_min"]:.1%} of its snapshots, alpha {s["alpha"]:.3f}, D(1 km) of '
                  f'each subband alone scaled to 60 MHz / the true value {min(per):.3f}-{max(per):.3f}')


def test_a_delete_one_value_is_the_value_of_the_remaining_data():
    """ds.JACKKNIFE_RULE (refactor chat 2026-12-09): every delete-one value of a jackknife is the value of the remaining
    data by the same function as the full value.  (a) An hour whose source climbs steeply (28 to 40 deg: the squared slant
    factor falls from 3.5 to 2.1): each recorded delete-one value of the 10-minute-block jackknife is the hour's function
    applied to the fitted series with that block's snapshots taken out - its own antennas in use, antenna means and mean
    squared slant factor - and the jackknife errors are those of these values.  (b) The whole step (the reduction and the
    joint fit) run on the hour with one block unsolved in every subband gives the same values to 1e-4: what the joint fit,
    which is not redone per sample, leaves.  (c) The combined value combines the sources' delete-one values as it combines
    their values; a source without snapshots in a block keeps its full value when that block is deleted.  (d) The 6-hour
    window: each delete-one-hour value is the window's value of the five remaining hours."""
    def jk(v, ln=True):
        v = np.log(v) if ln else np.asarray(v, float)
        return math.sqrt((len(v) - 1) / len(v) * np.sum((v - v.mean()) ** 2))

    def make():
        return Hour(BANDS_LOW, [dict(name='SynJk', screen=dict(beta=1.89, r_diff60_m=20e3, speed_mps=150, dir_deg=60, seed=11),
                                     el0=28.0, el1=40.0)], seed=6)
    h = make()
    wi = {}
    rec = ds.analyze_hour([h.reduced(b, h.arrays(b)) for b in h.bands], window_input=wi)
    s, c = _src(rec, 'SynJk'), rec['combined']
    assert rec['status'] == 'measured' and rec['schema'] == ds.RECORD_SCHEMA == 10     # a change of the record's keys needs a new number
    assert rec['jackknife_widening']['delete_one_values'] == ds.JACKKNIFE_RULE
    one = s['jackknife_delete_one']
    six = [1, 2, 3, 4, 5, 6]
    assert sorted(one) == sorted(c['jackknife_delete_one']) == sorted(s['above_40MHz']['jackknife_delete_one']) == six
    # (a) the same function on the series without the block: the arrays are cut, not masked
    k0 = wi['sources']['SynJk']
    dT, el = k0['dT'], np.asarray(k0['elevation'], float)
    vT = np.isfinite(dT)
    used_t = np.any(list(k0['solved'].values()), axis=0)
    block = ds.block_index(wi['grid'], LST, DATE)[0]
    r, _ = ds.pair_geometry(wi['enu'])
    keys = ('D1km_60MHz_vertical_rad2', 'beta', *(f'{q}_vertical_m' for q in ds.SCALES))
    worst = 0.0
    for k in range(6):
        keep = block != k
        d, v, e, u = dT[:, keep], vT[:, keep], el[keep], used_t[keep]
        m2k = float(np.mean(ds.slant_factor_sq(e[u])))
        assert abs(one[k + 1]['slant_factor_sq_mean'] / m2k - 1) < 1e-12
        jv = ds._joint_values(d, v, ds._antennas_in_use(v), r, block[keep], m2k, 'the remaining snapshots',
                              ds._delete_block(d, v, r, block[keep], e, u))
        assert jv['jackknife_blocks'] == 5
        worst = max([worst] + [abs(jv[q] / one[k + 1][q] - 1) for q in keys])
        assert abs(one[k + 1]['D1km_60MHz_vertical_rad2'] * m2k / one[k + 1]['D1km_60MHz_slant_rad2'] - 1) < 1e-12
    assert worst < 1e-7, worst
    # the slant factor of the remaining snapshots is not the hour's: the source climbs, so the factor falls block by block
    m2 = s['slant_factor_sq_mean']
    m2k = [one[k]['slant_factor_sq_mean'] for k in range(1, 7)]
    assert m2k == sorted(m2k) and m2k[0] < m2 < m2k[5] and (m2k[5] - m2k[0]) / m2 > 0.05, (m2, m2k)
    # the jackknife errors are those of the recorded delete-one values (in ln for D and r_diff)
    rel_v = s['D1km_60MHz_vertical_err_jackknife_rad2'] / s['D1km_60MHz_vertical_rad2']
    rel_s = s['D1km_60MHz_slant_err_jackknife_rad2'] / s['D1km_60MHz_slant_rad2']
    assert abs(rel_v / jk([one[k]['D1km_60MHz_vertical_rad2'] for k in range(1, 7)]) - 1) < 1e-12
    assert abs(rel_s / jk([one[k]['D1km_60MHz_slant_rad2'] for k in range(1, 7)]) - 1) < 1e-12
    assert abs(s['beta_err_jackknife'] / jk([one[k]['beta'] for k in range(1, 7)], ln=False) - 1) < 1e-12
    for name in ds.SCALES:
        q = f'{name}_vertical_m'
        assert abs(s[f'{name}_vertical_err_jackknife_m'] / (s[q] * jk([one[k][q] for k in range(1, 7)])) - 1) < 1e-12
    # with the hour's slant factor in every delete-one value the vertical and the slant value had one relative error
    assert abs(rel_v / rel_s - 1) > 0.01, (rel_v, rel_s)
    # (b) the whole step on the remaining snapshots: the same screen, gains and noise with one block unsolved everywhere
    chain = 0.0
    for k in (0, 5):
        s2 = _src(make().record(extra_unsolved={b: {'SynJk': np.flatnonzero(block == k)} for b in BANDS_LOW}), 'SynJk')
        assert s2['jackknife_blocks'] == 5 and abs(s2['slant_factor_sq_mean'] / one[k + 1]['slant_factor_sq_mean'] - 1) < 1e-12
        chain = max([chain] + [abs(s2[q] / one[k + 1][q] - 1) for q in keys])
    assert chain < 1e-4, chain
    # (c) the combination.  One source: its delete-one values (the combined fit is of the same curve over the same factor)
    cj = c['jackknife_delete_one']
    for k in range(1, 7):
        assert abs(cj[k]['D1km_60MHz_vertical_rad2'] / one[k]['D1km_60MHz_vertical_rad2'] - 1) < 1e-12
        assert abs(cj[k]['beta'] - one[k]['beta']) < 1e-4
        assert all(abs(cj[k][f'{q}_m'] / one[k][f'{q}_vertical_m'] - 1) < 1e-4 for q in ds.SCALES)
    assert abs(c['D1km_60MHz_vertical_err_jackknife_rad2'] / s['D1km_60MHz_vertical_err_jackknife_rad2'] - 1) < 1e-9
    # two sources: a second one made of the first (other slant factors, and no snapshots in block 6)
    o2 = {k: dict(one[k], slant_factor_sq_mean=1.5 * (1 + 0.01 * k) * one[k]['slant_factor_sq_mean']) for k in range(1, 6)}
    for k in o2:
        o2[k]['D1km_60MHz_vertical_rad2'] = o2[k]['D1km_60MHz_slant_rad2'] / o2[k]['slant_factor_sq_mean']
    two = dict(s, source='Second', slant_factor_sq_mean=1.5 * m2, D1km_60MHz_vertical_rad2=s['D1km_60MHz_slant_rad2'] / (1.5 * m2),
               jackknife_delete_one=o2, jackknife_curves_60MHz={k: s['jackknife_curves_60MHz'][k] for k in range(1, 6)})
    cc = ds.combine_sources([s, two])
    cd = cc['jackknife_delete_one']
    assert cc['jackknife_blocks'] == 6 and sorted(cd) == [1, 2, 3, 4, 5, 6]
    for k in range(1, 6):
        gd = math.sqrt(one[k]['D1km_60MHz_vertical_rad2'] * o2[k]['D1km_60MHz_vertical_rad2'])
        assert abs(cd[k]['D1km_60MHz_vertical_rad2'] / gd - 1) < 1e-12
        assert abs(cd[k]['beta'] - one[k]['beta']) < 1e-4            # the same curve twice, each over its own factor
        gm = math.sqrt(one[k]['slant_factor_sq_mean'] * o2[k]['slant_factor_sq_mean'])
        rk = one[k]['r_diff_60MHz_vertical_m'] * (gm / one[k]['slant_factor_sq_mean']) ** (1 / one[k]['beta'])
        assert abs(cd[k]['r_diff_60MHz_m'] / rk - 1) < 1e-4
    # block 6, in which the second source has no snapshots: its full curve and value enter
    gd = math.sqrt(one[6]['D1km_60MHz_vertical_rad2'] * two['D1km_60MHz_vertical_rad2'])
    assert abs(cd[6]['D1km_60MHz_vertical_rad2'] / gd - 1) < 1e-12
    kb = {round(b['r_lo'], 6): b for b in two['curve_60MHz']}
    rows = [(math.sqrt(a['r_med'] * kb[round(a['r_lo'], 6)]['r_med']),
             math.sqrt(a['D'] / one[6]['slant_factor_sq_mean'] * kb[round(a['r_lo'], 6)]['D'] / two['slant_factor_sq_mean']))
            for a in s['jackknife_curves_60MHz'][6] if round(a['r_lo'], 6) in kb]
    f6 = ds.fit_power_law([x[0] for x in rows], [x[1] for x in rows])
    assert abs(cd[6]['beta'] - f6['beta']) < 1e-6 and abs(cd[6]['r_diff_60MHz_m'] / f6['r_diff_m'] - 1) < 1e-6
    assert abs(cc['D1km_60MHz_vertical_err_jackknife_rad2'] / (cc['D1km_60MHz_vertical_rad2'] * jk(
        [cd[k]['D1km_60MHz_vertical_rad2'] for k in range(1, 7)])) - 1) < 1e-12
    # (d) the 6-hour window: each delete-one-hour value is the window's value of the five remaining hours
    n = night_six()
    w = ds.analyze_window(n.inputs)
    sw = w['sources'][0]
    ow = sw['jackknife_delete_one']
    assert w['status'] == 'measured' and sorted(ow) == sorted(w['combined']['jackknife_delete_one']) == [1, 2, 3, 4, 5, 6]
    rw, _ = ds.pair_geometry(n.enu)
    worst_w = 0.0
    for k in range(6):
        s5 = ds._window_source('SynNight', [x for j, x in enumerate(n.inputs) if j != k], w['subbands'], n.enu, rw)
        rest = n.solved.copy()
        rest[k * N_SNAP:(k + 1) * N_SNAP] = False
        m5 = float(np.mean(ds.slant_factor_sq(n.elev[rest])))
        assert s5['jackknife_blocks'] == 5 and abs(s5['slant_factor_sq_mean'] / m5 - 1) < 1e-9
        assert abs(ow[k + 1]['slant_factor_sq_mean'] / m5 - 1) < 1e-9
        worst_w = max([worst_w] + [abs(s5[q] / ow[k + 1][q] - 1) for q in keys])
    assert worst_w < 1e-7, worst_w
    relw_v = sw['D1km_60MHz_vertical_err_jackknife_raw_rad2'] / sw['D1km_60MHz_vertical_rad2']
    relw_s = sw['D1km_60MHz_slant_err_jackknife_raw_rad2'] / sw['D1km_60MHz_slant_rad2']
    assert abs(relw_v / jk([ow[k]['D1km_60MHz_vertical_rad2'] for k in range(1, 7)]) - 1) < 1e-12
    assert abs(relw_s / jk([ow[k]['D1km_60MHz_slant_rad2'] for k in range(1, 7)]) - 1) < 1e-12
    mw = [ow[k]['slant_factor_sq_mean'] for k in range(1, 7)]
    # the source sets: without the last hour the factor is smallest
    assert mw == sorted(mw, reverse=True) and mw[0] / mw[5] > 1.1, mw
    assert abs(relw_v / relw_s - 1) > 0.05, (relw_v, relw_s)
    REPORT.append(f'delete-one values (JACKKNIFE_RULE): an hour with the source climbing 28-40 deg (squared slant factor '
                  f'{m2:.3f}; of the delete-one samples {m2k[0]:.3f}-{m2k[5]:.3f}): the recorded delete-one values against the '
                  f"hour's function on the series cut to the remaining snapshots differ by at most {worst:.1e} (relative), "
                  f'against the whole step (reduction, joint fit) on the hour with the block unsolved by at most {chain:.1e}; '
                  f'raw jackknife of D(1 km): slant {rel_s:.2%}, vertical {rel_v:.2%}.  6-hour window (source setting 62-30 '
                  f'deg; squared slant factor of the delete-one samples {mw[5]:.3f}-{mw[0]:.3f}): delete-one-hour values '
                  f"against the window's value of the five remaining hours differ by at most {worst_w:.1e}; raw jackknife of "
                  f'D(1 km): slant {relw_s:.2%}, vertical {relw_v:.2%}')


def test_six_hour_window_is_not_available_without_its_conditions():
    """A window gives 'not available' with the reason, and never a value: without hour means (reduced schema 1), with a
    bandpass table that changes inside it or is not named, or with no source that passes the window's OWN admission (the
    solved fraction over the window, the dispersive check about the window mean).  An hour in which the hourly fit did not
    admit the source does not refuse the window: it is listed."""
    n = night_six()
    key = f'window{ds.WINDOW_HOURS}h'
    quiet = dict(log=lambda *a: None)
    v = _copy_inputs(n.inputs)
    for x in v[2]['subbands'].values():
        x['hour_mean'] = None
    w = ds.analyze_window(v)
    assert w['status'] == 'not available' and w['reasons'][0].startswith(ds.NO_HOUR_MEANS + ' (LST 05h'), w['reasons']
    assert 'combined' not in w and 'sources' not in w
    v = _copy_inputs(n.inputs)
    other = '/nonexistent/calibration_2024-12-23_02h.B.flagged'
    v[4]['subbands']['46MHz']['bandpass_table'] = other
    w = ds.analyze_window(v)
    assert w['status'] == 'not available' and 'combined' not in w and len(w['reasons']) == 1, w['reasons']
    assert 'bandpass table changes inside the window in subband 46MHz' in w['reasons'][0] and f'LST 07h: {other}' in w['reasons'][0]
    rec, cols = ds.night_windows(DATE, v, **quiet)
    assert rec['n_windows'] == 1 and rec['n_windows_measured'] == 0 and set(cols) == set(NIGHT_LSTS[:6])
    for c in cols.values():                        # the reason, and no value
        assert set(c) == {key, key + '_status'} and c[key + '_status'].startswith('not available: the bandpass table changes')
    v = _copy_inputs(n.inputs)
    v[0]['subbands']['18MHz']['bandpass_table'] = None
    w = ds.analyze_window(v)
    assert w['status'] == 'not available' and 'no bandpass table is named' in w['reasons'][0] and 'combined' not in w
    # the hourly fit's admission does not decide: with the source not admitted in LST 04h the window has the same value,
    # and lists the five hours in which the hourly fit admitted it
    w0 = ds.analyze_window(n.inputs)
    v = _copy_inputs(n.inputs)
    v[1]['sources']['SynNight'].update(admitted=False, reasons=['synthetic hourly reason'])
    w = ds.analyze_window(v)
    five = [x for x in NIGHT_LSTS[:6] if x != '04h']
    assert w['status'] == 'measured' and w['combined']['sources'] == ['SynNight'] and not w['reasons'], w['reasons']
    assert w['combined']['D1km_60MHz_vertical_rad2'] == w0['combined']['D1km_60MHz_vertical_rad2']
    assert w['hours_admitted_by_the_hourly_fit'] == {'SynNight': five} and w['sources'][0]['hours_admitted_by_the_hourly_fit'] == five
    assert w['sources'][0]['hourly_fit']['04h'] == 'not admitted: synthetic hourly reason'
    _, cols = ds.night_windows(DATE, v, **quiet)
    assert all(c[key + '_sources'] == ['SynNight'] and c[key + '_sources_hourly_admission']
               == ['SynNight: 03h 05h 06h 07h 08h (5 of 6 hours)'] for c in cols.values()), cols
    # the window's own admission, first test: solved in fewer than 90% of the window's snapshots (one hour mostly unsolved)
    v = _copy_inputs(n.inputs)
    sv = v[2]['sources']['SynNight']
    sv['solved'] = {b: x & (np.arange(len(x)) >= 0.7 * len(x)) for b, x in sv['solved'].items()}
    w = ds.analyze_window(v)
    assert w['status'] == 'not available' and "no source passes the window's own admission (SynNight: solved in fewer than 90% of " \
        "the window's snapshots in 18MHz" in w['reasons'][0], w['reasons']
    sv_fraction = w['sources'][0]['solved_fraction_min']
    assert 0.8 < sv_fraction < 0.9 and not w['sources'][0]['admitted'] and w['combined']['n_sources'] == 0
    _, cols = ds.night_windows(DATE, v, **quiet)
    assert all(set(c) == {key, key + '_status'} for c in cols.values()), cols           # the reason, and no value
    # a source without the hourly joint fit's dT series in one hour has no window series
    v = _copy_inputs(n.inputs)
    for k in ('dT', 'use', 'elevation', 'dphi'):
        v[3]['sources']['SynNight'].pop(k)
    w = ds.analyze_window(v)
    assert w['status'] == 'not available' and 'SynNight: no fitted dT series of the source in LST 06h' in w['reasons'][0], w['reasons']
    # second test: a source whose phase scales as nu is not dispersive over the window either (it is in no hourly value,
    # and the window does not let it in)
    flat = Night(BANDS_HIGH, dict(beta=1.89, r_diff60_m=20e3, speed_mps=150, dir_deg=60, seed=22, L0_m=3000.0e3), seed=4,
                 dispersive=False)
    assert all(not _src(r, 'SynNight')['admitted'] for r in flat.records)
    w = ds.analyze_window(flat.inputs)
    sf = w['sources'][0]
    assert w['status'] == 'not available' and 'SynNight: not dispersive: excess falls as nu^' in w['reasons'][0], w['reasons']
    assert abs(sf['alpha'] - 2) <= 0.2 and not sf['admitted'] and sf['hours_admitted_by_the_hourly_fit'] == [], sf['alpha']
    assert w['hours_admitted_by_the_hourly_fit'] == {'SynNight': []}
    # too few subbands in every hour for the fit of the hour means (three values per antenna and hour)
    v = _copy_inputs(n.inputs)
    for b in BANDS_LOW[:len(BANDS_LOW) - ds.WINDOW_MIN_SUBBANDS + 1]:
        v[3]['subbands'].pop(b)
    w = ds.analyze_window(v)
    assert w['status'] == 'not available' and len(w['subbands']) == ds.WINDOW_MIN_SUBBANDS - 1, w['reasons']
    assert f'fewer than the {ds.WINDOW_MIN_SUBBANDS} that the fit of the hour means needs' in w['reasons'][0], w['reasons']
    _, cols = ds.night_windows(DATE, v, **quiet)
    assert all(set(c) == {key, key + '_status'} for c in cols.values()), cols
    # reduced schema 1 (no hour means): every hour of the night reads the same reason, in a window or not
    v = _copy_inputs(n.inputs)
    for h in v:
        for x in h['subbands'].values():
            x['hour_mean'] = None
    _, cols = ds.night_windows(DATE, v, **quiet)
    assert all(c[key + '_status'].startswith('not available: ' + ds.NO_HOUR_MEANS) and set(c) == {key, key + '_status'}
               for c in cols.values()), cols
    _, cols = ds.night_windows(DATE, v[:2], **quiet)
    assert [c[key + '_status'] for c in cols.values()] == ['not available: ' + ds.NO_HOUR_MEANS] * 2, cols
    # a measured window: its value in the row of each of its hours; an hour the run refused has the reason
    rec, cols = ds.night_windows(DATE, n.inputs, [{'lst': '09h', 'reason': 'synthetic refusal'}], **quiet)
    wr = rec['windows'][0]
    assert rec['n_windows_measured'] == 1 and wr['number'] == 1 and [h['window'] for h in rec['hours']] == ['LST 03h-08h'] * 6
    for lst in NIGHT_LSTS[:6]:
        c = cols[lst]
        assert c[key] == 'LST 03h-08h' and c[key + '_status'] == 'measured' and c[key + '_sources'] == ['SynNight']
        assert c[key + '_sources_hourly_admission'] == ['SynNight: 03h 04h 05h 06h 07h 08h (6 of 6 hours)']
        assert c[ds._suffixed('D1km_60MHz_vertical_err_jackknife_raw_rad2', ds.WINDOW_SUFFIX)] == wr['combined'][
            'D1km_60MHz_vertical_err_jackknife_raw_rad2'] > 0
        assert set(c) == set(ds.WINDOW_COLUMNS)
        assert c[ds._suffixed('D1km_60MHz_vertical_rad2', ds.WINDOW_SUFFIX)] == wr['combined']['D1km_60MHz_vertical_rad2']
        assert set(c) <= set(ds.WINDOW_COLUMNS) and set(ds.WINDOW_COLUMNS) <= set(ds.NIGHT_COLUMNS)
    assert cols['09h'] == {key + '_status': 'not available: the hour was refused by this run'}
    assert rec['window_rule'] == ds.WINDOW_RULE and rec['method'] == ds.WINDOW_METHOD and rec['schema'] == ds.RECORD_SCHEMA
    # five hours: no window; each hour says why
    rec, cols = ds.night_windows(DATE, n.inputs[:5], **quiet)
    assert rec['n_windows'] == 0 and all('in no 6-hour window' in c[key + '_status'] and '5 hours' in c[key + '_status']
                                         for c in cols.values()), cols
    REPORT.append('6-hour window, not available (a reason, never a value): reduced schema 1 (no hour means); a bandpass table '
                  "that changes inside the window or is not named; no source that passes the window's own admission (solved in "
                  f"{sv_fraction:.1%} of the window's snapshots; a source whose phase scales as nu: alpha {sf['alpha']:+.2f}; "
                  f'no dT series in one hour); fewer than {ds.WINDOW_MIN_SUBBANDS} subbands in every hour; fewer than 6 contiguous '
                  'hours.  A source the hourly fit did not admit in one hour: the window has the same value and lists the five '
                  f'hours. Example: "{w["reasons"][0][:140]}..."')


def test_window_plan_edges_and_gaps():
    """Windows are 6 contiguous hours cut from the start of each run of contiguous hours; the hours left over, and hours
    around a gap, are in no window and say why."""
    def hours(lsts, late=None, missing=()):
        out = []
        for i, lst in enumerate(lsts):
            if lst in missing:
                continue
            t0 = 5.0e9 + 3590.0 * i
            out.append({'lst': lst, 't_first': t0 + (late or {}).get(lst, 0.0), 't_last': t0 + 3580.0})
        return out

    def names(hs, plan):
        w, left = plan
        return [[hs[i]['lst'] for i in x] for x in w], sorted(hs[i]['lst'] for i in left)
    twelve = ['%02dh' % h for h in range(1, 13)]
    hs = hours(twelve)
    assert names(hs, ds.plan_windows(hs)) == ([twelve[:6], twelve[6:]], [])
    hs = hours(twelve[::-1])[::-1]                 # given out of order: time decides
    w, left = ds.plan_windows(hours(twelve)[::-1])
    assert len(w) == 2 and not left
    hs = hours(twelve[:11])
    w, left = ds.plan_windows(hs)
    assert names(hs, (w, left)) == ([twelve[:6]], twelve[6:11])
    assert all('LST 01h-11h, 11 hours' in x and 'gives 1 window' in x and 'leaves 5 hours' in x for x in left.values()), left
    hs = hours(twelve, missing=['05h'])            # a missing hour ends the run: 01h-04h (no window), 06h-12h (one window)
    assert names(hs, ds.plan_windows(hs)) == ([twelve[5:11]], ['01h', '02h', '03h', '04h', '12h'])
    hs = hours(twelve[:6], late={'01h': 1200.0})   # a short first hour (it starts 20 minutes late) is an hour like any other
    assert names(hs, ds.plan_windows(hs)) == ([twelve[:6]], [])
    hs = hours(twelve[:6], late={'04h': 700.0})    # 710 s without data between 03h and 04h: two runs of 3, no window
    assert names(hs, ds.plan_windows(hs)) == ([], twelve[:6])
    hs = hours(['03h'])
    w, left = ds.plan_windows(hs)
    assert not w and 'LST 03h, 1 hour)' in left[0] and 'leaves 1 hour' in left[0], left
    assert ds.plan_windows([]) == ([], {})



def _small_peel_arrays(band='50MHz', A=20, T=40, C=4, seed=0):
    rng = np.random.default_rng(seed)
    g = (np.exp(1j * rng.uniform(-0.3, 0.3, (A, C, T)))[None] * np.array([0.66, 0.02, 0.02, 0.62])[:, None, None, None])
    src = [dict(name='CasA', gains=g.astype(np.complex64), solved=np.ones(T, bool), elevation=np.full(T, 45.0))]
    arr = peel_arrays(band, src)
    arr['frequencies_hz'] = band_channels(band, C)
    arr['times_mjd_seconds'] = times_mjd_s(T)
    meta = json.loads(str(arr['metadata_json']))
    meta['n_ms'] = T
    arr['metadata_json'] = np.array(json.dumps(meta))
    arr['ms_names'] = arr['ms_names'][:T]
    return arr


def _write(path, arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        np.savez(f, **arrays)
    return path


def test_malformed_inputs_are_refused_and_nothing_is_written():
    base = os.path.join(_SCRATCH, 'malformed')
    good_name = f'50MHz_{DATE}_{LST}_sky.npz'

    def meta_with(arr, **kw):
        m = json.loads(str(arr['metadata_json']))
        m.update(kw)
        return np.array(json.dumps(m))

    def case(label, mutate=None, name=good_name, raw=None, expect=None):
        d = os.path.join(base, label)
        out = os.path.join(base, label + '_out')
        a = _small_peel_arrays()
        if mutate:
            mutate(a)
        p = os.path.join(d, name)
        if raw is not None:
            os.makedirs(d, exist_ok=True)
            with open(p, 'wb') as f:
                f.write(raw)
        else:
            _write(p, a)
        try:
            ds.reduce_file(p, out, POSITIONS_CSV)
        except ds.DiffScaleRefusal as e:
            assert expect is None or expect in str(e), (label, str(e))
            assert not os.path.exists(out) or os.listdir(out) == [], (label, os.listdir(out))
            return str(e)
        raise AssertionError(f'{label}: not refused')

    def setk(k, v):
        return lambda a: a.__setitem__(k, v)

    cases = [
        ('name', None, '50MHz_2024-12-22_03h.npz', None, 'not a peel-solution file name'),
        ('rfi_pass', None, f'50MHz_{DATE}_{LST}_rfi.npz', None, 'only the sky pass'),
        ('not_npz', None, good_name, b'this is not an npz file', 'not a readable npz'),
        ('schema', lambda a: a.__setitem__('metadata_json', meta_with(a, schema_version=1)), good_name, None, 'schema_version'),
        ('stage', lambda a: a.__setitem__('metadata_json', meta_with(a, stage='rfi')), good_name, None, 'stage'),
        ('band_mismatch', lambda a: a.__setitem__('metadata_json', meta_with(a, band='55MHz')), good_name, None, 'metadata says'),
        ('date_mismatch', lambda a: a.__setitem__('metadata_json', meta_with(a, date='2024-12-23')), good_name, None, 'metadata says'),
        ('n_ms', lambda a: a.__setitem__('metadata_json', meta_with(a, n_ms=41)), good_name, None, 'n_ms'),
        # a file of LST 03h under the name of 04h, and one of the next night: name and metadata agree, the times do not
        ('other_hour', None, f'50MHz_{DATE}_04h_sky.npz', None, 'are not in LST 04h of 2024-12-22'),
        ('other_night', lambda a: a['times_mjd_seconds'].__iadd__(86400.0), good_name, None, 'are not in LST 03h of 2024-12-22'),
        ('no_such_hour', None, f'50MHz_{DATE}_24h_sky.npz', None, '24h'),
        ('freq_outside', lambda a: a.__setitem__('frequencies_hz', a['frequencies_hz'] + 5e6), good_name, None, 'outside'),
        ('freq_count', lambda a: a.__setitem__('frequencies_hz', a['frequencies_hz'][:3]), good_name, None, 'channel frequencies'),
        ('freq_order', lambda a: a.__setitem__('frequencies_hz', a['frequencies_hz'][::-1].copy()), good_name, None, 'increasing'),
        ('dtype', lambda a: a.__setitem__('gains', a['gains'].astype(np.complex128)), good_name, None, 'complex64'),
        ('jones', lambda a: a.__setitem__('jones_order', np.array(['xx', 'yy', 'xy', 'yx'])), good_name, None, 'Jones'),
        ('solved_shape', lambda a: a.__setitem__('solved', a['solved'][:, :-1]), good_name, None, 'solved shape'),
        ('solved_dtype', lambda a: a.__setitem__('solved', a['solved'].astype(np.int8)), good_name, None, 'boolean'),
        ('missing_key', lambda a: a.pop('elevation_deg'), good_name, None, 'missing arrays'),
        ('times', lambda a: a['times_mjd_seconds'].__setitem__(5, a['times_mjd_seconds'][4]), good_name, None, 'increasing'),
        ('dup_antennas', lambda a: a['antenna_indices'].__setitem__(3, 2), good_name, None, 'distinct'),
        ('nan_where_solved', lambda a: a['gains'].__setitem__((0, 0, 3, 1, 7), np.nan), good_name, None, 'non-finite gain'),
        ('elevation', lambda a: a['elevation_deg'].__setitem__((0, 2), np.nan), good_name, None, 'elevation'),
        ('unknown_antenna', lambda a: a['antenna_indices'].__setitem__(4, 999), good_name, None, 'not in the positions'),
        ('dup_source', None, good_name, None, None),
    ]
    msgs = []
    for label, mut, name, raw, expect in cases:
        if label == 'dup_source':
            def mut(a):
                for k in ('gains', 'elevation_deg', 'solved', 'accepted', 'converged', 'niters'):
                    a[k] = np.concatenate([a[k], a[k]])
                a['source_indices'] = np.arange(2)
                a['source_names'] = np.array(['CasA', 'CasA'])
            expect = 'duplicate source'
        msgs.append(case(label, mut, name, raw, expect))
    REPORT.append(f'malformed inputs: {len(cases)} cases refused, nothing written')
    # the good file passes, and positions that are not near the Earth's surface or not unique refuse
    p = _write(os.path.join(base, 'good', good_name), _small_peel_arrays())
    out = os.path.join(base, 'good_out')
    dst, summ = ds.reduce_file(p, out, POSITIONS_CSV)
    assert os.path.exists(dst) and summ['snapshots'] == 40
    with open(os.path.join(base, 'dup.csv'), 'w') as f:
        f.write('index,x_m,y_m,z_m\n0,1,2,3\n0,1,2,3\n')
    for text, expect in (('index,x_m,y_m,z_m\n0,1,2,3\n0,1,2,3\n', 'given twice'), ('idx,a,b,c\n0,1,2,3\n', 'header'),
                         ('index,x_m,y_m,z_m\n0,1,nan,3\n', 'non-finite')):
        fp = os.path.join(base, 'pos.csv')
        with open(fp, 'w') as f:
            f.write(text)
        try:
            ds.positions_from_file(fp)
            raise AssertionError('positions file not refused: ' + text)
        except ds.DiffScaleRefusal as e:
            assert expect in str(e), str(e)
    try:
        ds.antenna_enu({'xyz': {i: (float(i), 0.0, 0.0) for i in range(20)}, 'frame': 'itrf', 'source': 'x', 'n_rows': 20,
                        'flag_row': None}, np.arange(20), 'x')
        raise AssertionError('ITRF positions far from the Earth surface not refused')
    except ds.DiffScaleRefusal as e:
        assert 'Earth surface' in str(e)
    try:
        ds.positions_from_bandpass_table('/nonexistent/table.B.flagged')
        raise AssertionError('missing bandpass table not refused')
    except ds.DiffScaleRefusal as e:
        assert '--positions' in str(e)


def test_hour_refusals():
    h, _ = hour_iso()
    r1 = h.reduced('55MHz', h.arrays('55MHz'))
    r2 = h.reduced('64MHz', h.arrays('64MHz'))
    for label, reds, expect in (
            ('two dates', [r1, dict(r2, date='2024-12-23')], 'more than one hour'),
            ('a band twice', [r1, dict(r2, band='55MHz')], 'given twice'),
            ('antennas', [r1, dict(r2, arrays=dict(r2['arrays'], antenna_indices=r2['arrays']['antenna_indices'] + 1))],
             'antenna indices differ'),
            ('positions', [r1, dict(r2, arrays=dict(r2['arrays'], positions_enu_m=r2['arrays']['positions_enu_m'] + 0.01))],
             'positions differ'),
            ('none', [], 'no reduced')):
        try:
            ds.analyze_hour(reds)
            raise AssertionError(label + ' not refused')
        except ds.DiffScaleRefusal as e:
            assert expect in str(e), (label, str(e))
    # snapshots of one subband that fall on one grid point
    t = times_mjd_s(10)
    try:
        ds.time_grid([t, np.sort(np.r_[t[:5], t[5:] + 1.0, t[5] - 0.5])])
        raise AssertionError('two snapshots on one grid point not refused')
    except ds.DiffScaleRefusal:
        pass
    try:
        ds.exclusion_status(LST, DATE, ['55MHz'], decisions=os.path.join(_SCRATCH, 'no_such_decisions.csv'))
        raise AssertionError('a missing exclusion list not refused')
    except ds.DiffScaleRefusal as e:
        assert '--no-exclusions' in str(e)


def test_time_grid_and_ten_minute_blocks():
    t = times_mjd_s()
    t2 = np.delete(t + 0.4, [10, 11, 200])
    grid, idx = ds.time_grid([t, t2])
    assert len(grid) == N_SNAP and np.array_equal(idx[0], np.arange(N_SNAP)) and len(idx[1]) == N_SNAP - 3
    blk, outside, prov = ds.block_index(grid, LST, DATE)
    assert outside == 0 and blk[0] == 0 and blk[-1] == 5 and np.all(np.diff(blk) >= 0)
    assert np.bincount(blk).min() >= 58, np.bincount(blk)
    blk2, outside2, _ = ds.block_index(np.r_[grid[0] - 30.0, grid], LST, DATE)
    assert outside2 == 1 and blk2[0] == 0


def test_product_names_round_trip():
    from exopipe.common import products
    names = [ds.product_name('reduced', '50MHz', lst='03h', epoch='20241222T044805', ext='.npz')]
    names += [ds.product_name(k, 'Full', lst='03h', epoch='20241222T044805', ext=e)
              for k, e in (('record', '.json'), ('sources', '.csv'), ('dr', '.csv'), ('plot', '.png'))]
    names.append(ds.product_name('windows', None, date=DATE, n_hours=12, ext='.json'))
    names.append(ds.product_name('night', None, date=DATE, n_hours=3, ext='.csv'))
    for n in names:
        ext = os.path.splitext(n)[1]
        f = products.parse_name(n[:-len(ext)] + '.fits')
        assert products.build_name(**dict(f, ext=ext)) == n, n
    assert names[0].startswith('diffscaleReduced_50MHz_') and names[-1].startswith('diffscaleNight_Full_')
    assert names[-2].startswith('diffscaleWindows_Full_') and names[-2].endswith('_N012.json'), names[-2]


def _cli(*args, env=None):
    e = dict(os.environ, **(env or {}))
    e.setdefault('TMPDIR', _SCRATCH)
    return subprocess.run([sys.executable, '-m', 'exopipe.phase1.diffractive_scale'] + list(args), cwd=ROOT, env=e,
                          capture_output=True, text=True, timeout=1800)


def _sha(path):
    import hashlib
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


# what an hour record without a value and without a limit has beside its older entries (record schema 9)
NO_HEADLINE = dict(headline=dict({'status': ds.NO_MEASUREMENT, 'fit': None, 'sources': [], 'subbands': {}, 'subbands_left_out': {},
                                  'left_out_reasons': {}, 'data_problem_subbands': {}, 'reasons': {}, 'lower_limit': None, 'limit_beside_value': None, 'no_limit_reason': None,
                                  'no_value_status': ds.NO_MEASUREMENT},
                                 **dict.fromkeys(ds.HEADLINE_VALUES + list(ds.EXTRAPOLATED))),
                   status_text=ds.NO_MEASUREMENT, status_all_subbands=ds.NO_MEASUREMENT, no_measurement_reasons_all_subbands={},
                   low_band_excess={}, jupiter_elevation_deg=None, outer_antennas_missing={})


def test_night_table_in_time_order():
    """The night table lists the hours by UTC start, not by LST label (LST 22h of a date can precede its LST 03h in UTC);
    a refused hour, which has no UTC span, follows the timed rows."""
    out = os.path.join(_SCRATCH, 'night_order')
    os.makedirs(out)
    for lst, t0 in (('03h', '2024-12-22T04:48:05'), ('22h', '2024-12-21T23:48:00'), ('10h', '2024-12-22T11:47:00')):
        rec = dict(schema=ds.RECORD_SCHEMA, date=DATE, lst=lst, status='no measurement', utc_start=t0, utc_end=t0,
                   subbands=[], combined={}, exclusion={'checked': False}, no_measurement_reasons={}, **NO_HEADLINE)
        with open(os.path.join(out, f'{ds.TARGETS["record"]}_Full_I_deep_NoTaper_Robust+0.0_LST{lst}_x.json'), 'w') as f:
            json.dump(rec, f)
    refused = [dict(date=DATE, lst='01h', status='refused', refusal='synthetic refusal', reasons='synthetic refusal'),
               dict(date=DATE, lst='03h', status='refused', refusal='synthetic refusal of 03h', reasons='synthetic refusal of 03h')]
    dst = ds.write_night_table(out, DATE, refused, [out], log=lambda *a: None)
    import csv as _csv
    with open(dst) as f:
        rows = list(_csv.DictReader(f.read().splitlines()[1:]))
    assert [r['lst'] for r in rows] == ['22h', '03h', '10h', '01h'], rows
    r03 = rows[1]
    assert r03['status'] == 'no measurement' and r03['record'].startswith(ds.TARGETS['record']), r03
    assert r03['refusal'].startswith('this run refused the hour') and 'synthetic refusal of 03h' in r03['refusal'], r03
    assert rows[3]['status'] == 'refused' and rows[3]['refusal'] == 'synthetic refusal', rows[3]
    assert {r[f'window{ds.WINDOW_HOURS}h_status'] for r in rows} == {ds.NOT_FITTED_BY_THIS_RUN}     # no hour fitted by this call
    REPORT.append('night table: rows by UTC start (22h, 03h, 10h), the refused 01h last; a refusal of 03h, which has an '
                  'earlier record, keeps that record\'s row with the refusal in its own column')


def test_the_night_table_refuses_a_record_of_another_schema():
    """review 2026-12-09.  An hour record of the night written under another RECORD_SCHEMA refuses the night's table, the
    record named (it was left out without a word: its hour missing from the table, or a refused hour shown without the
    record that stands); nothing of the night is written - no table and, from finish_night, no window record.  A record of
    another night does not concern this one, and once the record is replaced the table is written."""
    out = os.path.join(_SCRATCH, 'night_schema')
    os.makedirs(out)

    def put(lst, t0, schema, date=DATE, tag='x'):
        rec = dict(schema=schema, date=date, lst=lst, status='no measurement', utc_start=t0, utc_end=t0, subbands=[],
                   combined={}, exclusion={'checked': False}, no_measurement_reasons={}, **NO_HEADLINE)
        name = f'{ds.TARGETS["record"]}_Full_I_deep_NoTaper_Robust+0.0_LST{lst}_{tag}.json'
        with open(os.path.join(out, name), 'w') as f:
            json.dump(rec, f)
        return name
    quiet = lambda *a: None                                           # noqa: E731
    n03 = put('03h', '2024-12-22T04:48:05', ds.RECORD_SCHEMA)
    n04 = put('04h', '2024-12-22T05:48:05', ds.RECORD_SCHEMA - 1)
    put('05h', '2024-12-23T06:48:05', ds.RECORD_SCHEMA - 1, date='2024-12-23', tag='othernight')
    night_files = lambda: sorted(glob.glob(os.path.join(out, ds.TARGETS['night'] + '_*'))         # noqa: E731
                                 + glob.glob(os.path.join(out, ds.TARGETS['windows'] + '_*')))
    refused_04 = [dict(date=DATE, lst='04h', status='refused', refusal='synthetic refusal of 04h', reasons='synthetic refusal')]
    said = []
    for what, call in (('the run did not fit the hour', lambda: ds.write_night_table(out, DATE, [], [out], log=quiet)),
                       ('the run refused the hour', lambda: ds.write_night_table(out, DATE, refused_04, [out], log=quiet)),
                       ('the end of a night', lambda: ds.finish_night(out, DATE, refused_04, [], [{'lst': '04h', 'reason': 'x'}],
                                                                    [out], log=quiet))):
        try:
            call()
        except ds.DiffScaleRefusal as e:
            said.append(str(e))
        else:
            raise AssertionError(f'{what}: a record of schema {ds.RECORD_SCHEMA - 1} did not refuse the night table')
        assert n04 in said[-1] and f'record schema {ds.RECORD_SCHEMA - 1}' in said[-1] and 'LST 04h' in said[-1], said[-1]
        assert n03 not in said[-1] and 'othernight' not in said[-1], said[-1]
        assert night_files() == [], (what, night_files())
    put('04h', '2024-12-22T05:48:05', ds.RECORD_SCHEMA + 1)             # a later schema is another schema too
    try:
        ds.write_night_table(out, DATE, [], [out], log=quiet)
        raise AssertionError('a record of a later schema did not refuse the night table')
    except ds.DiffScaleRefusal as e:
        assert n04 in str(e) and f'record schema {ds.RECORD_SCHEMA + 1}' in str(e), e
    put('04h', '2024-12-22T05:48:05', ds.RECORD_SCHEMA)                 # the hour fitted again: its record replaced
    dst = ds.finish_night(out, DATE, [], [], [], [out], log=quiet)
    import csv as _csv
    with open(dst) as f:
        rows = list(_csv.DictReader(f.read().splitlines()[1:]))
    assert [r['lst'] for r in rows] == ['03h', '04h'] and [r['record'] for r in rows] == [n03, n04], rows
    assert len(night_files()) == 2, night_files()
    with open(os.path.join(out, f'{ds.TARGETS["record"]}_Full_I_deep_NoTaper_Robust+0.0_LST06h_x.json'), 'w') as f:
        f.write('[1, 2]')
    try:
        ds.write_night_table(out, DATE, [], [out], log=quiet)
        raise AssertionError('a file that is not an hour record did not refuse the night table')
    except ds.DiffScaleRefusal as e:
        assert 'LST06h' in str(e) and 'not an hour record' in str(e), e
    REPORT.append(f'night table: an hour record of record schema {ds.RECORD_SCHEMA - 1} (or {ds.RECORD_SCHEMA + 1}) in the '
                  f'folder refuses the night\'s table and windows by name, whether the run left the hour alone or refused it; '
                  f'nothing of the night is written; another night\'s record does not refuse; refusal: "{said[0][:140]}..."')


def test_a_refused_night_does_not_end_a_run_over_several_nights():
    """review 2026-12-09 (of 235a8c6..8bc6d2d).  The refusal of a night's table and windows is that night's alone: 'run'
    and 'refit' over two nights (the same LST hour of 2024-12-22 and 2024-12-23), with an hour record of another
    RECORD_SCHEMA among the FIRST night's records, write nothing of the first night's table and windows, fit and tabulate
    the second night, and end with exit code 3 and the list of the refused nights and their records.  (The refusal left
    the loop over the hours: the second night was neither fitted nor tabulated.)"""
    import csv as _csv
    from exopipe.common import exclusions as ex
    bands, date2 = ['41MHz', '55MHz', '69MHz', '82MHz'], '2024-12-23'
    start = lambda d: min(s[1] - (s[0] - 1) * ex.SLOT_S for s in ex.interval_slots(LST, d))        # noqa: E731
    shift = start(date2) - start(DATE)                                  # the same LST hour one night later (a sidereal day)
    assert 86163.0 < shift < 86165.0, shift
    root = os.path.join(_SCRATCH, 'nights', 'Run_synthetic')
    h = Hour(bands, [dict(name='SynD', screen=dict(beta=1.8, r_diff60_m=12e3, seed=51))], seed=9)
    for b in bands:
        a = h.arrays(b)
        write_peel_file(root, b, a)
        meta = dict(json.loads(str(a['metadata_json'])), date=date2)
        _write(os.path.join(root, b, 'peeling_solutions', f'{b}_{date2}_{LST}_sky.npz'),
               dict(a, times_mjd_seconds=a['times_mjd_seconds'] + shift, metadata_json=np.array(json.dumps(meta))))
    out = os.path.join(_SCRATCH, 'nights', 'out')
    os.makedirs(out)

    def put(name, date, lst, schema):
        with open(os.path.join(out, name), 'w') as f:
            json.dump(dict(schema=schema, date=date, lst=lst, status='no measurement', utc_start=date + 'T10:47:10',
                           utc_end=date + 'T11:47:00', subbands=[], combined={}, exclusion={'checked': False},
                           no_measurement_reasons={}), f)
    stale = f'{ds.TARGETS["record"]}_Full_I_deep_NoTaper_Robust+0.0_LST09h_stale.json'
    put(stale, DATE, '09h', ds.RECORD_SCHEMA - 1)

    def records():
        got = {}
        for x in sorted(os.listdir(out)):
            if x.startswith(ds.TARGETS['record'] + '_') and x.endswith('.json') and 'stale' not in x and 'junk' not in x:
                with open(os.path.join(out, x)) as f:
                    got[json.load(f)['date']] = x
        return got

    def night_files(date):
        tok = '_{0}-{0}_'.format(date.replace('-', ''))
        kinds = (ds.TARGETS['night'] + '_', ds.TARGETS['windows'] + '_')
        return sorted(x for x in os.listdir(out) if tok in x and x.startswith(kinds))

    def table(date):
        with open(os.path.join(out, next(x for x in night_files(date) if x.startswith(ds.TARGETS['night'] + '_')))) as f:
            return list(_csv.DictReader(f.read().splitlines()[1:]))
    # ---- 'run' (the command line): the stale record is the only file in the output folder
    p = _cli('run', root, '--out', out, '--positions', POSITIONS_CSV, '--no-exclusions', '--no-plot')
    assert 'Traceback' not in p.stderr, p.stderr[-3000:]
    recs = records()
    assert sorted(recs) == [DATE, date2], (
        f'hour records of {sorted(recs)}: the refusal of the night {DATE} ended the run before the night {date2}', p.stderr[-1500:])
    val = {}
    for d in (DATE, date2):
        with open(os.path.join(out, recs[d])) as f:
            r = json.load(f)
        assert r['status'] == 'measured' and r['schema'] == ds.RECORD_SCHEMA and r['lst'] == LST, (d, r['status'])
        assert r['ten_minute_slots']['snapshots_outside_hour'] == 0, (d, r['ten_minute_slots'])
        val[d] = r['combined']['D1km_60MHz_vertical_rad2']
    assert night_files(DATE) == [], night_files(DATE)
    assert [x.split('_')[0] for x in night_files(date2)] == [ds.TARGETS['night'], ds.TARGETS['windows']], night_files(date2)
    rows = table(date2)
    assert [(r['date'], r['lst'], r['status'], r['record']) for r in rows] == [(date2, LST, 'measured', recs[date2])], rows
    assert float(rows[0]['D1km_60MHz_vertical_rad2']) == val[date2]
    assert len(os.listdir(os.path.join(out, 'reduced'))) == 8
    assert p.returncode == ds.REFUSED_EXIT_CODE, (p.returncode, p.stderr[-2000:])
    err = p.stderr.strip()
    assert err.startswith('REFUSED: the table and 6-hour windows of 1 of the 2 night(s) of this run are not written'), err[:300]
    assert f'night {DATE}: 1 hour record(s)' in err and stale in err and 'LST 09h' in err, err
    assert f'record schema {ds.RECORD_SCHEMA - 1}' in err and f'night {date2}' not in err, err
    said = [x for x in p.stdout.splitlines() if x.startswith('REFUSED night')]
    assert len(said) == 1 and said[0].startswith(f'REFUSED night {DATE} (its table and 6-hour windows are not written; the '
                                                 'run goes on with its other nights): '), said
    run_msg = err
    # ---- the remedy the message names: the record moved out, 'refit' tabulates both nights
    os.remove(os.path.join(out, stale))
    quiet = lambda *a: None                                           # noqa: E731
    reduced = os.path.join(out, 'reduced')
    assert ds.refit([reduced], out, no_exclusions=True, plot=False, log=quiet) == 0
    assert len(night_files(DATE)) == 2 and len(night_files(date2)) == 2 and records() == recs
    assert [(r['date'], r['record']) for r in table(DATE)] == [(DATE, recs[DATE])]
    # ---- 'refit' with the record back: the first night's earlier table and window record stay byte-identical, the second
    #      night's are written again (removed here first)
    put(stale, DATE, '09h', ds.RECORD_SCHEMA - 1)
    kept = {x: _sha(os.path.join(out, x)) for x in night_files(DATE)}
    for x in night_files(date2):
        os.remove(os.path.join(out, x))
    log = []
    try:
        ds.refit([reduced], out, no_exclusions=True, plot=False, log=log.append)
        raise AssertionError('refit returned although a night was refused its table')
    except ds.NightsRefused as e:
        assert [n['date'] for n in e.nights] == [DATE] and e.refusals == 0, e.nights
        assert stale in e.nights[0]['reason'] and e.nights[0]['reason'] in str(e) and '1 of the 2 night(s)' in str(e), e
    assert kept == {x: _sha(os.path.join(out, x)) for x in night_files(DATE)} and len(kept) == 2
    assert len(night_files(date2)) == 2 and [(r['date'], r['status']) for r in table(date2)] == [(date2, 'measured')]
    assert [x[:24] for x in log if x.startswith('REFUSED')] == [f'REFUSED night {DATE}'], [x[:60] for x in log]
    # ---- both nights refused: both are listed, each with its own record, and neither night's files change
    stale2 = f'{ds.TARGETS["record"]}_Full_I_deep_NoTaper_Robust+0.0_LST10h_stale.json'
    put(stale2, date2, '10h', ds.RECORD_SCHEMA + 1)
    kept = {x: _sha(os.path.join(out, x)) for x in night_files(DATE) + night_files(date2)}
    try:
        ds.refit([reduced], out, no_exclusions=True, plot=False, log=quiet)
        raise AssertionError('refit returned although both nights were refused their tables')
    except ds.NightsRefused as e:
        assert [n['date'] for n in e.nights] == [DATE, date2] and '2 of the 2 night(s)' in str(e), e
        assert stale in e.nights[0]['reason'] and stale2 not in e.nights[0]['reason'], e.nights[0]
        assert stale2 in e.nights[1]['reason'] and stale not in e.nights[1]['reason'], e.nights[1]
        assert f'record schema {ds.RECORD_SCHEMA + 1}' in e.nights[1]['reason'] and 'LST 10h' in e.nights[1]['reason']
    assert kept == {x: _sha(os.path.join(out, x)) for x in kept} and len(kept) == 4
    # ---- a file that is not an hour record: its night cannot be told, so it refuses every night (and says so); the run
    #      still goes through its nights and lists them
    os.remove(os.path.join(out, stale))
    os.remove(os.path.join(out, stale2))
    junk = f'{ds.TARGETS["record"]}_Full_I_deep_NoTaper_Robust+0.0_LST11h_junk.json'
    with open(os.path.join(out, junk), 'w') as f:
        f.write('[1, 2]')
    try:
        ds.refit([reduced], out, no_exclusions=True, plot=False, log=quiet)
        raise AssertionError('refit returned although a file in the folder is not an hour record')
    except ds.NightsRefused as e:
        assert [n['date'] for n in e.nights] == [DATE, date2], e.nights
        assert all(junk in n['reason'] and 'every night in this folder' in n['reason'] for n in e.nights), e.nights
    assert kept == {x: _sha(os.path.join(out, x)) for x in kept}
    assert records() == recs
    REPORT.append(f'two nights (LST {LST} of {DATE} and {date2}), an hour record of record schema {ds.RECORD_SCHEMA - 1} among the '
                  f'first night\'s: run fits both hours, writes nothing of the first night\'s table and windows, tabulates the '
                  f'second night and exits {ds.REFUSED_EXIT_CODE} with the list; refit the same, the first night\'s earlier '
                  f'table and window record byte-identical; two refused nights are both listed, each with its own record; a '
                  f'file that is not an hour record refuses every night; the run\'s last message: "{run_msg[:420]}..."')


def test_command_line_end_to_end():
    """run, reduce and fit on a synthetic folder <root>/<band>/peeling_solutions/ (4 subbands and a fifth that a synthetic
    data_decisions.csv excludes, a dispersive and a non-dispersive source), positions from the fixture."""
    bands, left_out = ['41MHz', '55MHz', '69MHz', '82MHz'], '59MHz'
    root = os.path.join(_SCRATCH, 'cli', 'Run_synthetic')
    h = Hour(bands + [left_out], [dict(name='SynD', screen=dict(beta=1.8, r_diff60_m=12e3, seed=51)),
                                  dict(name='SynN', screen=dict(beta=1.8, r_diff60_m=12e3, seed=52), dispersive=False)], seed=9)
    files = {b: write_peel_file(root, b, h.arrays(b)) for b in bands + [left_out]}
    dd = os.path.join(_SCRATCH, 'cli', 'data_decisions.csv')
    with open(dd, 'w') as f:
        f.write(f'lst,subband,date,verdict,reason\n03h,{left_out},2024-12-22,exclude,synthetic test row\n')
    out1 = os.path.join(_SCRATCH, 'cli', 'out_run')
    t0 = time.time()
    p = _cli('run', root, '--out', out1, '--positions', POSITIONS_CSV, '--decisions', dd)
    t_run = time.time() - t0
    assert p.returncode == 0, p.stderr[-3000:] + p.stdout[-2000:]
    red = sorted(os.listdir(os.path.join(out1, 'reduced')))
    assert len(red) == 5 and all(x.startswith('diffscaleReduced_') and x.endswith('.npz') for x in red), red
    top = sorted(x for x in os.listdir(out1) if x != 'reduced')
    kinds = sorted(x.split('_')[0] for x in top)
    assert kinds == ['diffscale', 'diffscaleDr', 'diffscaleNight', 'diffscalePlot', 'diffscaleSources', 'diffscaleWindows'], top
    recp = os.path.join(out1, next(x for x in top if x.startswith('diffscale_')))
    with open(recp) as f:
        rec = json.load(f)
    assert rec['status'] == 'measured' and rec['combined']['sources'] == ['SynD'], rec['combined'].get('sources')
    assert any('not dispersive' in x for x in _src(rec, 'SynN')['reasons'])
    assert rec['exclusion']['checked'] and rec['exclusion']['excluded_subbands'] == [left_out], rec['exclusion']
    # the excluded subband: its reduced product is written, and it is in no fit, named
    assert sum(f'_{left_out}_' in x for x in red) == 1 and [s['band'] for s in rec['subbands']] == sorted(bands), rec['subbands']
    assert rec['subbands_excluded'] == [left_out], rec['subbands_excluded']
    from exopipe.phase3.core import exclusions as ex
    assert rec['exclusion']['hour_excluded_full'] == ex.Exclusions(path=dd).is_excluded(LST, 'Full', DATE)
    assert {s['band']: s['input_sha256'] for s in rec['subbands']} == {b: _sha(files[b]) for b in bands}
    assert rec['antenna_positions']['source'].startswith('file:') and rec['subbands_missing'] == [
        b for b in cfg.ALL_SUBBANDS if b not in files]
    for k in ('peel_settings', 'code', 'settings'):
        assert rec[k], k
    for csvp in (x for x in top if x.endswith('.csv')):
        with open(os.path.join(out1, csvp)) as f:
            first = f.readline()
        assert first.startswith('# provenance: ')
        prov = json.loads(first[len('# provenance: '):])
        assert 'code' in prov and 'settings' in prov and prov['record_schema'] == ds.RECORD_SCHEMA, csvp
        assert prov['scale_definition'] == ds.SCALE_DEFINITION, csvp
        if not csvp.startswith('diffscaleNight'):
            assert {i['input_sha256'] for i in prov['inputs']} == {_sha(files[b]) for b in bands}
    with open(os.path.join(out1, 'reduced', red[0]), 'rb') as f:
        z = np.load(io.BytesIO(f.read()), allow_pickle=False)
        rp = json.loads(str(z['provenance_json']))
    assert rp['input']['sha256'] in {_sha(x) for x in files.values()} and rp['antenna_positions']['source'].startswith('file:')
    assert rp['peel_settings'] == {'maxiter': 5, 'tolerance': 1e-4, 'peeliter': 3} and rp['bandpass_table']
    assert rp['schema'] == 2 and rp['code']['step_version'] == ds.REDUCE_STEP_VERSION
    assert z['hour_mean_phasor'].shape == (2, CH_PER_BAND, 352) and z['hour_mean_phasor'].dtype == np.complex64
    png = os.path.join(out1, next(x for x in top if x.startswith('diffscalePlot')))
    with open(png, 'rb') as f:
        assert f.read(8) == b'\x89PNG\r\n\x1a\n'
    night = os.path.join(out1, next(x for x in top if x.startswith('diffscaleNight')))
    with open(night) as f:
        lines = f.read().splitlines()
    assert len(lines) == 3 and lines[2].split(',')[2] == 'measured' and night.endswith('_N001.csv'), lines    # the hour's status
    # the night's 6-hour windows: one hour is in no window, and says so in the night table and in the window record
    import csv as _csv
    wkey = f'window{ds.WINDOW_HOURS}h'
    nrow = list(_csv.DictReader(lines[1:]))[0]
    assert nrow['status'] == nrow['status_all_subbands'] == 'measured' and nrow['status_text'] == 'measured (subbands above 40 MHz: SynD 4)' and nrow['headline_fit'] == 'subbands above 40 MHz', nrow
    assert nrow['headline_beta'] == nrow[ds._a40('beta')] and nrow['headline_sources'] == 'SynD', nrow
    assert nrow[wkey + '_status'].startswith('not available: in no 6-hour window') and not nrow[wkey], nrow[wkey + '_status']
    assert not nrow[ds._suffixed('D1km_60MHz_vertical_rad2', ds.WINDOW_SUFFIX)]
    assert float(nrow['D1km_60MHz_vertical_err_widened_jackknife_rad2']) == rec['combined'][
        'D1km_60MHz_vertical_err_widened_jackknife_rad2'] and float(nrow['jackknife_widening_factor_D1km_60MHz']) == ds.JACKKNIFE_WIDENING_D1KM
    assert float(nrow['beta_err_widened_jackknife']) == rec['combined']['beta_err_widened_jackknife']
    assert float(nrow['jackknife_widening_factor_beta']) == ds.JACKKNIFE_WIDENING_BETA and not nrow[wkey + '_sources_hourly_admission']
    wname = next(x for x in top if x.startswith('diffscaleWindows'))
    with open(os.path.join(out1, wname)) as f:
        wrec = json.load(f)
    assert wname.endswith('_N001.json') and wrec['n_windows'] == 0 and wrec['hours'][0]['lst'] == LST
    assert wrec['hours'][0]['window_status'] == nrow[wkey + '_status'] and len(wrec['hours'][0]['reduced_files']) == 4
    # reduce + fit give the same hour
    out2 = os.path.join(_SCRATCH, 'cli', 'out_steps')
    p = _cli('reduce', *(files[b] for b in bands), '--out', os.path.join(out2, 'reduced'), '--positions', POSITIONS_CSV)
    assert p.returncode == 0, p.stderr[-3000:]
    reds = sorted(os.path.join(out2, 'reduced', x) for x in os.listdir(os.path.join(out2, 'reduced')))
    p = _cli('fit', *reds, '--out', out2, '--no-exclusions', '--no-plot')
    assert p.returncode == 0, p.stderr[-3000:]
    res = json.loads(p.stdout.strip().splitlines()[-1])
    assert res['status'] == 'measured' and abs(res['D1km_60MHz_vertical_rad2'] /
                                               rec['combined']['D1km_60MHz_vertical_rad2'] - 1) < 1e-12, res
    with open(res['products']['record']) as f:
        recf = json.load(f)
    assert recf['exclusion'] == {'checked': False, 'reason': '--no-exclusions given'}
    assert list(res)[:3] == ['status', 'status_text', 'headline'] and res['status_all_subbands'] == 'measured', res     # the headline first
    assert res['headline']['beta'] == recf['headline']['beta'] == recf['combined_above_40MHz']['beta'], res['headline']
    # the same hour without the exclusion holds the fifth subband, and its value differs
    p = _cli('fit', *[os.path.join(out1, 'reduced', x) for x in red], '--out', os.path.join(_SCRATCH, 'cli', 'out_all'),
             '--no-exclusions', '--no-plot')
    assert p.returncode == 0, p.stderr[-3000:]
    res5 = json.loads(p.stdout.strip().splitlines()[-1])
    with open(res5['products']['record']) as f:
        rec5 = json.load(f)
    assert [s['band'] for s in rec5['subbands']] == sorted(files) and rec5['subbands_excluded'] == []
    assert res5['D1km_60MHz_vertical_rad2'] != res['D1km_60MHz_vertical_rad2'], res5
    # refit (review 2026-12-08): every hour in folders of reduced products, without the peel solutions; the reduced products
    # are read, never rewritten; the same value as run; the night table is written; --out may not hold the inputs
    red_sha = {x: _sha(os.path.join(out1, 'reduced', x)) for x in red}
    out3 = os.path.join(_SCRATCH, 'cli', 'out_refit')
    p = _cli('refit', out1, '--out', out3, '--decisions', dd)
    assert p.returncode == 0, p.stderr[-3000:] + p.stdout[-2000:]
    assert {x: _sha(os.path.join(out1, 'reduced', x)) for x in red} == red_sha
    top3 = sorted(os.listdir(out3))
    assert sorted(x.split('_')[0] for x in top3) == ['diffscale', 'diffscaleDr', 'diffscaleNight', 'diffscalePlot',
                                                      'diffscaleSources', 'diffscaleWindows'], top3
    with open(os.path.join(out3, next(x for x in top3 if x.startswith('diffscale_')))) as f:
        rec3 = json.load(f)
    assert rec3['status'] == 'measured' and rec3['exclusion'] == rec['exclusion']
    assert rec3['combined']['D1km_60MHz_vertical_rad2'] == rec['combined']['D1km_60MHz_vertical_rad2']
    assert rec3['combined_above_40MHz']['status'] == rec['combined_above_40MHz']['status']
    with open(os.path.join(out3, next(x for x in top3 if x.startswith('diffscaleNight')))) as f:
        lines3 = f.read().splitlines()
    assert len(lines3) == 3 and lines3[2].split(',')[2] == 'measured', lines3
    # reduced products of schema 1 (made before the hour means were kept: the same arrays without hour_mean_phasor) give the
    # same hourly values, and the 6-hour column reads 'not available: the reduced product holds no hour means'; a schema-2
    # product without its hour means is refused
    old = os.path.join(_SCRATCH, 'cli', 'reduced_schema1')
    os.makedirs(old)
    for x in red:
        with open(os.path.join(out1, 'reduced', x), 'rb') as f:
            z1 = dict(np.load(io.BytesIO(f.read()), allow_pickle=False))
        z1.pop('hour_mean_phasor')
        bad2 = dict(z1)
        pv = json.loads(str(z1['provenance_json']))
        pv['schema'] = 1
        z1['provenance_json'] = np.array(json.dumps(pv))
        with open(os.path.join(old, x), 'wb') as f:
            np.savez(f, **z1)
    out4 = os.path.join(_SCRATCH, 'cli', 'out_refit_schema1')
    p = _cli('refit', old, '--out', out4, '--decisions', dd, '--no-plot')
    assert p.returncode == 0, p.stderr[-3000:] + p.stdout[-2000:]
    top4 = sorted(os.listdir(out4))
    with open(os.path.join(out4, next(x for x in top4 if x.startswith('diffscale_')))) as f:
        rec4 = json.load(f)
    assert rec4['status'] == 'measured' and rec4['combined']['D1km_60MHz_vertical_rad2'] == rec['combined']['D1km_60MHz_vertical_rad2']
    assert rec4['combined']['beta'] == rec['combined']['beta'] and rec4['combined_above_40MHz']['status'] == 'measured'
    with open(os.path.join(out4, next(x for x in top4 if x.startswith('diffscaleNight')))) as f:
        row4 = list(_csv.DictReader(f.read().splitlines()[1:]))[0]
    assert row4[wkey + '_status'] == 'not available: ' + ds.NO_HOUR_MEANS, row4[wkey + '_status']
    assert float(row4['D1km_60MHz_vertical_rad2']) == rec['combined']['D1km_60MHz_vertical_rad2']
    # review 2026-12-09: an hour record of another record schema in the output folder refuses the night's table and
    # windows by name (exit code 3, no traceback); the night's earlier table and window record stay byte-identical
    stale = f'{ds.TARGETS["record"]}_Full_I_deep_NoTaper_Robust+0.0_LST09h_stale.json'
    with open(os.path.join(out4, stale), 'w') as f:
        json.dump(dict(rec4, lst='09h', schema=ds.RECORD_SCHEMA - 1), f)
    night4 = {x: _sha(os.path.join(out4, x)) for x in top4 if x.startswith(('diffscaleNight', 'diffscaleWindows'))}
    assert len(night4) == 2, top4
    p = _cli('refit', old, '--out', out4, '--decisions', dd, '--no-plot')
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'Traceback' not in p.stderr, (
        f'exit code {p.returncode}: the stale record did not refuse the night table', p.stderr[-2000:])
    assert stale in p.stderr and f'record schema {ds.RECORD_SCHEMA - 1}' in p.stderr and 'LST 09h' in p.stderr, p.stderr[-2000:]
    assert sorted(os.listdir(out4)) == sorted(top4 + [stale])
    assert night4 == {x: _sha(os.path.join(out4, x)) for x in night4}
    os.remove(os.path.join(out4, stale))
    half = os.path.join(_SCRATCH, 'cli', 'reduced_schema2_no_means')
    os.makedirs(half)
    with open(os.path.join(half, red[0]), 'wb') as f:
        np.savez(f, **bad2)
    p = _cli('refit', half, '--out', os.path.join(_SCRATCH, 'cli', 'out_refit_no_means'), '--no-exclusions', '--no-plot')
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'hour_mean_phasor' in p.stdout + p.stderr, p.stdout[-1000:] + p.stderr[-1000:]
    p = _cli('refit', os.path.join(out1, 'reduced'), '--out', os.path.join(out1, 'reduced'), '--no-exclusions')
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'holds the reduced inputs' in p.stderr, p.stderr[-1000:]
    p = _cli('refit', os.path.join(_SCRATCH, 'cli', 'no_such_folder'), '--out', os.path.join(_SCRATCH, 'cli', 'out_refit_none'),
             '--no-exclusions')
    assert p.returncode == ds.REFUSED_EXIT_CODE and not os.path.exists(os.path.join(_SCRATCH, 'cli', 'out_refit_none'))
    # a rerun re-reduces (no stale skip)
    m0 = os.stat(os.path.join(out1, 'reduced', red[0])).st_mtime_ns
    p = _cli('run', root, '--out', out1, '--positions', POSITIONS_CSV, '--decisions', dd, '--no-plot')
    assert p.returncode == 0 and os.stat(os.path.join(out1, 'reduced', red[0])).st_mtime_ns > m0, p.stderr[-2000:]
    # a refused hour leaves nothing of it from this run, whether the refusal comes in the fit (a 20-antenna band-hour: every
    # band-hour reduced first) or in a reduction (schema 1): every earlier file stays byte for byte, no temporary file is
    # left, and the night table keeps the earlier record's row with the refusal and its reason (exit code 3)
    def state():
        st = {}
        for dp, _, fs in os.walk(out1):
            for x in fs:
                if not x.startswith(('diffscaleNight', 'diffscaleWindows')):          # the night's own summaries, rebuilt
                    q = os.path.join(dp, x)
                    st[os.path.relpath(q, out1)] = (os.stat(q).st_mtime_ns, _sha(q))
        return st
    before = state()
    schema1 = _small_peel_arrays('50MHz')
    meta = json.loads(str(schema1['metadata_json']))
    meta['schema_version'] = 1
    schema1['metadata_json'] = np.array(json.dumps(meta))
    refusals = []
    for label, bad, why in (('in the fit', _small_peel_arrays('50MHz'), ''),):
        write_peel_file(root, '50MHz', bad)
        p = _cli('run', root, '--out', out1, '--positions', POSITIONS_CSV, '--decisions', dd, '--no-plot')
        assert p.returncode == ds.REFUSED_EXIT_CODE and 'REFUSED hour 03h' in p.stdout, (label, p.returncode, p.stdout[-2000:])
        assert 'Traceback' not in p.stderr, p.stderr[-2000:]
        assert state() == before, (label, sorted(set(state()) ^ set(before)))
        nights = [x for x in os.listdir(out1) if x.startswith('diffscaleNight')]
        assert len(nights) == 1, nights
        with open(os.path.join(out1, nights[0])) as f:
            rows = list(_csv.DictReader(f.read().splitlines()[1:]))
        assert len(rows) == 1 and rows[0]['status'] == 'measured' and rows[0]['record'] == os.path.basename(recp), rows
        assert rows[0]['refusal'].startswith('this run refused the hour') and why in rows[0]['refusal'], rows[0]['refusal']
        refusals.append(f'{label}: ...{rows[0]["refusal"][-150:]}')
    # a refused band-hour (review 2026-12-08: a one-snapshot file) is left out; the hour is fitted from the remaining
    # subbands; the record and the night table list it with its input path and reason; nothing of it is written; exit code 3
    one = write_peel_file(root, '50MHz', _small_peel_arrays('50MHz', A=352, T=1))
    p = _cli('run', root, '--out', out1, '--positions', POSITIONS_CSV, '--decisions', dd, '--no-plot')
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'REFUSED band-hour 50MHz' in p.stdout, (p.returncode, p.stdout[-2000:])
    assert 'REFUSED hour' not in p.stdout and 'Traceback' not in p.stderr, p.stdout[-2000:] + p.stderr[-2000:]
    assert not [x for x in os.listdir(os.path.join(out1, 'reduced')) if '_50MHz_' in x]
    with open(recp) as f:
        rec1 = json.load(f)
    assert rec1['status'] == 'measured' and [x['band'] for x in rec1['subbands']] == bands, rec1['subbands']
    assert len(rec1['refused_subbands']) == 1 and rec1['refused_subbands'][0]['band'] == '50MHz'
    assert rec1['refused_subbands'][0]['input'] == os.path.abspath(one) and 'too small' in rec1['refused_subbands'][0]['reason']
    assert rec1['combined']['D1km_60MHz_vertical_rad2'] == rec['combined']['D1km_60MHz_vertical_rad2']
    nights = [x for x in os.listdir(out1) if x.startswith('diffscaleNight')]
    with open(os.path.join(out1, nights[0])) as f:
        rows = list(_csv.DictReader(f.read().splitlines()[1:]))
    assert len(rows) == 1 and rows[0]['status'] == 'measured' and not rows[0]['refusal'], rows
    assert json.loads(rows[0]['refused_subbands']) == rec1['refused_subbands']
    # every measured subband excluded: no fit and no earlier value replaced, and the reduced products are kept
    all_out = os.path.join(_SCRATCH, 'cli', 'data_decisions_all.csv')
    with open(all_out, 'w') as f:
        f.write('lst,subband,date,verdict,reason\n' + ''.join(f'03h,{b},2024-12-22,exclude,synthetic test row\n' for b in bands))
    two, out_two = os.path.join(_SCRATCH, 'cli', 'Run_two'), os.path.join(_SCRATCH, 'cli', 'out_two')
    for b in bands[:2]:
        with open(files[b], 'rb') as f:
            _write(os.path.join(two, b, 'peeling_solutions', os.path.basename(files[b])), dict(np.load(io.BytesIO(f.read()))))
    p = _cli('run', two, '--out', out_two, '--positions', POSITIONS_CSV, '--decisions', all_out, '--no-plot')
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'Traceback' not in p.stderr, p.stderr[-2000:]
    assert 'every measured subband of LST 03h 2024-12-22 is excluded by data_decisions.csv (41MHz, 55MHz): no fit' in p.stdout, p.stdout
    assert len(os.listdir(os.path.join(out_two, 'reduced'))) == 2 and not [x for x in os.listdir(out_two) if x.startswith('diffscale_')]
    refusals.append(f'one refused band-hour (one snapshot): hour measured from {len(bands)} subbands, listed: '
                    f'{rec1["refused_subbands"][0]["reason"][-110:]}')
    # every band-hour refused: the hour is refused, nothing of it written by this run, the earlier record stays
    before = state()
    only = os.path.join(_SCRATCH, 'cli', 'Run_one_bad')
    write_peel_file(only, '50MHz', _small_peel_arrays('50MHz', A=352, T=1))
    p = _cli('run', only, '--out', out1, '--positions', POSITIONS_CSV, '--decisions', dd, '--no-plot')
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'no band-hour survived' in p.stdout, p.stdout[-2000:]
    assert state() == before
    # ... and without an earlier record the refused hour's row says so, with no other status, after run and after refit
    p = _cli('run', only, '--out', os.path.join(_SCRATCH, 'cli', 'out_refused'), '--positions', POSITIONS_CSV, '--decisions', dd, '--no-plot')
    assert p.returncode == ds.REFUSED_EXIT_CODE, p.stderr[-2000:]
    for x in ('out_refused', 'out_refit_no_means'):
        dst = os.path.join(_SCRATCH, 'cli', x)
        with open(os.path.join(dst, next(y for y in os.listdir(dst) if y.startswith('diffscaleNight')))) as f:
            rows = list(_csv.DictReader(f.read().splitlines()[1:]))
        assert [(y['status'], y['status_all_subbands'], y['headline_beta']) for y in rows] == [('refused', '', '')], (x, rows)
    os.remove(one)
    # reduce: the good inputs are written, the refused ones listed with their reasons (exit code 3)
    out3 = os.path.join(_SCRATCH, 'cli', 'out_reduce_bad')
    bad_path = _write(os.path.join(_SCRATCH, 'cli', 'bad', f'50MHz_{DATE}_{LST}_sky.npz'), schema1)
    p = _cli('reduce', files['41MHz'], bad_path, '--out', out3, '--positions', POSITIONS_CSV)
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'Traceback' not in p.stderr, p.stderr[-2000:]
    written = os.listdir(out3)
    assert len(written) == 1 and '_41MHz_' in written[0] and written[0].startswith('diffscaleReduced_'), written
    listed = [json.loads(x) for x in p.stdout.strip().splitlines() if x.startswith('{"refused"')]
    assert len(listed) == 1 and listed[0]['refused'] == os.path.abspath(bad_path) and 'schema_version' in listed[0]['reason']
    assert 'REFUSED' in p.stderr and bad_path in p.stderr
    # an unreadable bandpass ANTENNA subtable (casacore error, or no casacore) and a reduced product whose provenance is not
    # JSON: exit code 3 with a message, no traceback
    bp = os.path.join(_SCRATCH, 'cli', 'bp_not_a_table')
    os.makedirs(os.path.join(bp, 'ANTENNA'), exist_ok=True)
    with open(os.path.join(bp, 'ANTENNA', 'table.dat'), 'wb') as f:
        f.write(b'not a casacore table')
    arr = _small_peel_arrays('41MHz')
    meta = json.loads(str(arr['metadata_json']))
    meta['bp_table'] = bp
    arr['metadata_json'] = np.array(json.dumps(meta))
    bpp = _write(os.path.join(_SCRATCH, 'cli', 'bpcase', f'41MHz_{DATE}_{LST}_sky.npz'), arr)
    p = _cli('reduce', bpp, '--out', os.path.join(_SCRATCH, 'cli', 'out_bp'))
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'REFUSED' in p.stderr and 'Traceback' not in p.stderr, p.stderr[-2000:]
    refusals.append('unreadable bandpass table: ' + p.stderr.strip()[:160])
    with open(reds[0], 'rb') as f:
        z = dict(np.load(io.BytesIO(f.read()), allow_pickle=False))
    z['provenance_json'] = np.array('{"schema": 1, not JSON')
    badred = os.path.join(_SCRATCH, 'cli', 'badred', os.path.basename(reds[0]))
    os.makedirs(os.path.dirname(badred), exist_ok=True)
    with open(badred, 'wb') as f:
        np.savez(f, **z)
    p = _cli('fit', badred, *reds[1:], '--out', os.path.join(_SCRATCH, 'cli', 'out_badred'), '--no-exclusions', '--no-plot')
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'provenance_json is not JSON' in p.stderr, p.stderr[-2000:]
    assert 'Traceback' not in p.stderr and not os.path.exists(os.path.join(_SCRATCH, 'cli', 'out_badred'))
    # the output directory may not be an input folder
    p = _cli('run', root, '--out', os.path.join(root, '41MHz', 'peeling_solutions'), '--positions', POSITIONS_CSV,
             '--no-exclusions')
    assert p.returncode == ds.REFUSED_EXIT_CODE and 'input folder' in p.stderr, p.stderr[-1000:]
    REPORT.append(f'command line: run on 5 subbands x 2 sources x 352 antennas x {N_SNAP} snapshots x {CH_PER_BAND} channels took {t_run:.0f} s '
                  f'(reduce + fit + plot); reduce/fit by hand gave the same combined value; refusals (exit code '
                  f'{ds.REFUSED_EXIT_CODE}; a refused hour writes nothing of it and leaves earlier files byte-identical; '
                  f'a refit into a folder holding an hour record of another record schema exits '
                  f'{ds.REFUSED_EXIT_CODE} naming it, the night\'s table and window record byte-identical): '
                  + ' | '.join(refusals))


TESTS = [test_a_constant_bandpass_phase_cancels_exactly, test_generator_matches_its_finite_screen,
         test_recovers_an_isotropic_screen_beta_1_89,
         test_recovers_an_anisotropic_screen, test_recovers_without_the_third_order_term,
         test_the_third_order_option_and_its_per_antenna_rule, test_instrument_terms_per_block_on_request,
         test_errors_suited_to_a_median_and_from_the_full_covariance,
         test_the_measurement_gate,
         test_recovers_a_strong_screen_with_phase_wraps, test_a_realistic_noise_floor_is_fitted_not_absorbed,
         test_the_dispersive_admission, test_solved_fraction_missing_subband_and_no_measurement,
         test_the_second_fit_has_its_own_admission, test_the_second_fit_is_tried_whatever_the_all_subband_fit_gives,
         test_the_source_table_has_the_errors_of_the_vertical_D_and_the_record_what_the_calibration_covers,
         test_slant_vertical_frequency_scaling_and_secondary_columns, test_the_scale_is_quoted_at_frequencies_of_the_band,
         test_the_widened_jackknife_and_its_calibration,
         test_the_censored_refit_calibration,
         test_the_check_of_the_fit_from_the_good_subbands,
         test_a_quiet_hour_is_refitted_without_its_highest_subbands, test_the_headline_is_the_fit_above_40_mhz,
         test_only_failures_in_the_highest_subbands_are_refitted, test_one_bad_subband_at_82_mhz,
         test_a_value_with_a_large_error_has_the_limit_beside_it, test_the_columns_of_earlier_tables_come_first, test_the_headline_without_a_value,
         test_only_a_data_problem_is_fitted_from_the_good_subbands, test_an_hour_with_bad_subbands_is_measured_from_its_good_ones,
         test_an_hour_without_a_value_gives_a_lower_limit, test_the_rules_of_the_lower_limit, test_the_hours_source_is_chosen_before_its_limit,
         test_a_limit_needs_enough_of_the_hour, test_the_error_of_the_lower_limit, test_the_scales_of_the_tables_are_marked_extrapolated,
         test_the_limit_calibration,
         test_the_low_band_excess_ratio, test_jupiter_elevation_without_the_network,
         test_the_plot_and_the_fit_command_quote_the_headline_first,
         test_the_reduction_keeps_each_hour_mean, test_six_hour_window_recovers_the_window_value,
         test_a_delete_one_value_is_the_value_of_the_remaining_data,
         test_six_hour_window_is_not_available_without_its_conditions, test_window_plan_edges_and_gaps,
         test_malformed_inputs_are_refused_and_nothing_is_written,
         test_hour_refusals, test_time_grid_and_ten_minute_blocks, test_product_names_round_trip,
         test_night_table_in_time_order, test_the_night_table_refuses_a_record_of_another_schema,
         test_a_refused_night_does_not_end_a_run_over_several_nights, test_command_line_end_to_end]


# ---- the design's validation ensemble (section 8.1): not run in CI; python tests/test_diffractive_scale.py --ensemble N ------
ENSEMBLE_CASES = {             # von Karman, outer scale 480 km, beta 1.89; r_diff at 60 MHz from the design's cases
    'quiet': dict(r_diff60_m=1.0e3 * 0.003 ** (-1 / 1.89)),                     # D(1 km, 60 MHz) = 0.003 rad^2
    'lofar': dict(r_diff60_m=10.0e3 * (60 / 150) ** (2 / 1.89)),                # r_diff = 10 km at 150 MHz
    'disturbed': dict(r_diff60_m=3.5e3 * (60 / 150) ** (2 / 1.89)),             # r_diff = 3.5 km at 150 MHz
    'aniso_q2': dict(r_diff60_m=10.0e3 * (60 / 150) ** (2 / 1.89), q=2.0),
    'aniso_q4': dict(r_diff60_m=10.0e3 * (60 / 150) ** (2 / 1.89), q=4.0),
}
ENSEMBLE_NOISE = 0.035         # a floor of ~1e-4 rad^2 at 60 MHz, the lowest the prototype measured
ENSEMBLE_DELAY_DRIFT_NS = 0.1  # five times DELAY_DRIFT_NS: a stress case


def _ensemble_one(args):
    case, i = args
    rng = np.random.default_rng(1000 * (list(ENSEMBLE_CASES).index(case) + 1) + i)
    sc = dict(beta=1.89, speed_mps=float(rng.uniform(100, 200)), dir_deg=float(rng.uniform(0, 360)),
              psi_deg=float(rng.uniform(0, 180)), seed=int(rng.integers(1 << 30)), **ENSEMBLE_CASES[case])
    h = Hour(BANDS_LOW, [dict(name='S', screen=sc)], seed=int(rng.integers(1 << 30)), noise=ENSEMBLE_NOISE,
             delay_drift_rms_ns=ENSEMBLE_DELAY_DRIFT_NS)
    rec = h.record()
    s = _src(rec, 'S')
    tr, ex, sv = h.truth('S'), h.expected('S'), h.screen('S')
    use, valid = h._use_valid('S')
    out = dict(case=case, i=i, input=sc, admitted=s['admitted'], reasons=s['reasons'], truth=dict(tr, bins=None), expected=ex,
               screen=sv)
    if 'beta' in s:
        an = s.get('anisotropy') or {}
        out['step'] = {k: s.get(k) for k in ('beta', 'beta_err_formal', 'beta_err_jackknife', 'r_diff_60MHz_slant_m',
                                             'r_diff_60MHz_slant_err_formal_m', 'D1km_60MHz_slant_rad2',
                                             'D1km_60MHz_slant_err_formal_rad2', 'D1km_60MHz_slant_err_jackknife_rad2',
                                             'noise_floor_60MHz_rad2', 'noise_floor_fraction_of_D1km',
                                             *(f'{q}_vertical{k}_m' for q in ds.SCALES for k in ('', '_err_jackknife')))}
        out['step'].update(q=an.get('q'), q_err_formal=an.get('q_err_formal'), q_err_jackknife=an.get('q_err_jackknife'),
                           psi_deg=an.get('psi_deg'), wrap_fraction=s['tec_fit']['residual_fraction_above_half_pi'])
    if sc.get('q', 1.0) > 1:
        D = expected_D(h.enu, h.t[valid[0]], h.modes['S'])
        r, th = ds.pair_geometry(h.enu)
        b2 = ds.binned(D, np.full(D.shape, 1000.0), r, use, th=th, angle_bins=True)
        fa = ds.fit_power_law([b['r_med'] for b in b2], [b['D'] for b in b2], th=[math.radians(b['th_med']) for b in b2])
        out['expected'].update(q=fa.get('q'), psi_deg=fa.get('psi_deg'))
    return out


def ensemble(n, workers, out_path):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(c, i) for c in ENSEMBLE_CASES for i in range(n)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_ensemble_one, jobs, chunksize=1))
    with open(out_path, 'w') as f:
        json.dump(res, f, default=float)
    print(f'{len(res)} screens in {time.time() - t0:.0f} s; results {out_path}')
    for c in ENSEMBLE_CASES:
        rr = [x for x in res if x['case'] == c]
        ok = [x for x in rr if 'step' in x]
        adm = sum(x['admitted'] for x in rr)

        def arr(f):
            return np.array([f(x) for x in ok], float)
        d_t1 = arr(lambda x: x['step']['D1km_60MHz_slant_rad2'] / x['truth']['D1km'] - 1)
        d_ex = arr(lambda x: x['step']['D1km_60MHz_slant_rad2'] / x['expected']['D1km'] - 1)
        t1_ex = arr(lambda x: x['truth']['D1km'] / x['expected']['D1km'] - 1)
        b_t1 = arr(lambda x: x['step']['beta'] - x['truth']['beta'])
        b_ex = arr(lambda x: x['step']['beta'] - x['expected']['beta'])
        b_sc = arr(lambda x: x['step']['beta'] - x['screen']['beta'])
        d_sc = arr(lambda x: x['step']['D1km_60MHz_slant_rad2'] / x['screen']['D1km'] - 1)
        ex_sc = arr(lambda x: x['expected']['D1km'] / x['screen']['D1km'] - 1)
        r_t1 = arr(lambda x: math.log(x['step']['r_diff_60MHz_slant_m'] / x['truth']['r_diff_60MHz_slant_m']))
        r_sc = arr(lambda x: math.log(x['step']['r_diff_60MHz_slant_m'] / x['screen']['r_diff_60MHz_slant_m']))
        cov_bf = np.mean(np.abs(b_t1) <= arr(lambda x: x['step']['beta_err_formal']))
        cov_bj = np.mean(np.abs(b_ex) <= arr(lambda x: x['step']['beta_err_jackknife']))
        cov_dj = np.mean(np.abs(arr(lambda x: math.log(x['step']['D1km_60MHz_slant_rad2'] / x['expected']['D1km'])))
                         <= arr(lambda x: x['step']['D1km_60MHz_slant_err_jackknife_rad2'] / x['step']['D1km_60MHz_slant_rad2']))
        cov_df = np.mean(np.abs(d_t1) <= arr(lambda x: x['step']['D1km_60MHz_slant_err_formal_rad2'] /
                                             x['truth']['D1km']))
        # the widened jackknife errors (each raw jackknife times its constant) against the noise-free values: T1 (the
        # same screen measured without noise) and, for D(1 km) and beta, the expectation
        wd, wb, wr = ds.JACKKNIFE_WIDENING_D1KM, ds.JACKKNIFE_WIDENING_BETA, ds.JACKKNIFE_WIDENING_RDIFF_60MHZ
        bj = arr(lambda x: x['step']['beta_err_jackknife'])
        dj = arr(lambda x: x['step']['D1km_60MHz_slant_err_jackknife_rad2'] / x['step']['D1km_60MHz_slant_rad2'])
        rj = arr(lambda x: x['step']['r_diff_60MHz_vertical_err_jackknife_m'] / x['step']['r_diff_60MHz_vertical_m'])
        ld = np.abs(arr(lambda x: math.log(x['step']['D1km_60MHz_slant_rad2'] / x['expected']['D1km'])))

        def cov(err, sig, f):
            return f'{np.mean(np.abs(err) <= f * sig):.2f} (raw {np.mean(np.abs(err) <= sig):.2f})'
        line = (f'{c}: {len(rr)} screens, {adm} admitted, {len(ok)} fitted | D(1 km): step/T1 - 1 median {np.median(d_t1):+.3f} '
                f'(16-84%: {np.percentile(d_t1, 16):+.3f} {np.percentile(d_t1, 84):+.3f}), step/expected - 1 mean '
                f'{np.mean(d_ex):+.3f}, T1/expected - 1 mean {np.mean(t1_ex):+.3f}, expected/screen - 1 mean {np.mean(ex_sc):+.3f}, '
                f'step/screen - 1 median {np.median(d_sc):+.3f} | beta: step - T1 median {np.median(b_t1):+.3f}, '
                f'step - expected mean {np.mean(b_ex):+.3f}, step - screen median {np.median(b_sc):+.3f} | ln r_diff: step - T1 '
                f'median {np.median(r_t1):+.3f}, step - screen median {np.median(r_sc):+.3f} | coverage (1 sigma): beta formal vs T1 '
                f'{cov_bf:.2f}, beta jackknife vs expected {cov_bj:.2f}, D(1 km) formal vs T1 {cov_df:.2f}, D(1 km) jackknife vs '
                f'expected {cov_dj:.2f} | widened jackknife, coverage (1 sigma): D(1 km) vs expected {cov(ld, dj, wd)}; beta vs T1 '
                f'{cov(b_t1, bj, wb)}, vs expected {cov(b_ex, bj, wb)}; ln r_diff(60 MHz) vs T1 {cov(r_t1, rj, wr)} | median raw '
                f'jackknife: beta {np.median(bj):.3f}, ln r_diff {np.median(rj):.3f}; median fitted floor / D(1 km) '
                f'{np.median(arr(lambda x: x["step"]["noise_floor_fraction_of_D1km"])):.4f}')
        if c.startswith('aniso'):
            q_t1 = arr(lambda x: x['step']['q'] / x['truth']['q'] - 1)
            q_ex = arr(lambda x: x['step']['q'] / x['expected']['q'] - 1)
            q_in = arr(lambda x: x['step']['q'] / x['input']['q'] - 1)
            p_t1 = arr(lambda x: _psi_diff(x['step']['psi_deg'], x['truth']['psi_deg']))
            p_in = arr(lambda x: _psi_diff(x['step']['psi_deg'], x['input']['psi_deg']))
            line += (f' | q: step/T1 - 1 median {np.median(q_t1):+.3f}, step/expected - 1 mean {np.mean(q_ex):+.3f}, '
                     f'step/input - 1 mean {np.mean(q_in):+.3f} | psi: |step - T1| median {np.median(p_t1):.1f} deg, '
                     f'|step - input| median {np.median(p_in):.1f} deg')
        print(line, flush=True)


def main():
    if '--ensemble' in sys.argv:
        k = sys.argv.index('--ensemble')
        n = int(sys.argv[k + 1])
        w = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 1
        out = (sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv
               else os.path.join(os.getcwd(), 'diffractive_scale_ensemble.json'))
        try:
            ensemble(n, w, out)
        finally:
            shutil.rmtree(_SCRATCH, ignore_errors=True)
        return 0
    ds.no_hugepage_madvise()                   # as main() does (numpy's huge-page madvise stalls in the kernel)
    failed = 0
    only = sys.argv[1:]
    run = [t for t in TESTS if not only or any(o in t.__name__ for o in only)]
    for t in run:
        t0 = time.time()
        try:
            t()
            print(f'PASS  {t.__name__} ({time.time() - t0:.0f} s)', flush=True)
        except Exception as e:                 # noqa: BLE001 (a failing test is reported, the others still run)
            failed += 1
            print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    print('\n'.join(['', 'measured:'] + ['  ' + x for x in REPORT]))
    print(f'{len(run) - failed}/{len(run)} passed')
    shutil.rmtree(_SCRATCH, ignore_errors=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
