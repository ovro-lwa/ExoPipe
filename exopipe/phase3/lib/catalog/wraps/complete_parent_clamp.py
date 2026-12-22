#!/usr/bin/env python3
"""Run production's tenmin_complete_parent.py in place with the bright-parent table's elevation BAND KEY clamped, as the
conformance runs (clv15 fix_ledger AMEND-20261222-ELEVATION-CONVENTIONS-A5-TENMIN-CONFORM-BRIGHT-SOURCE-TABLE-BAND-KEY-
CLAMPED; P6 of wraps/conform_noise.py).

The complete-parent table filter re-judges the conformance's rows. It exec's the table step of p3s2_conform.py from that
file's own text, once with the catalogued parents and once per threshold with the uncatalogued Master peaks added, and it
takes each row's margin from TI_FN. Both choose the row's elevation-band table by the formula elevation at the nominal
window mid-time. The 10-minute floor is the exact elevation, so a row it admits can have a formula elevation just below the
lowest band's edge (25 deg): the unpatched script then judges that row, and measures its margin, with the all-elevation
table, while the conformance judged it with the el25-35 table.

What the runner changes, each text required exactly once (the script is read, patched in memory and run as __main__; no
file is edited):
  C1  the table segment is compiled after the conformance runner's own P6 patch (the whole module passes that runner's
      patch texts and census first: another version of the module refuses here as it does in the conformance);
  C2  the segment's namespace holds that runner's hook (mode passthrough): its removals() is the conformance's clamp, with
      each row's own formula elevation kept for the pulsar test;
  C3, C4  the two TI_FN calls receive the clamped key. TI_FN uses the elevation for the band label only; the elev_deg
      column stays the row's formula elevation.
A formula elevation in [min, floor) deg takes the lowest band; below min the runner refuses; NaN and every other elevation
are unchanged, so without such a row the output is the unpatched script's, byte for byte.

env EXOPIPE3_TABLE_KEY_CLAMP='<min_deg>,<floor_deg>' (tier_sublst.table_key_clamp_env, the conformance's value), and the
conformance's P3_CADENCE=10min and P3_TABLE_ELEV=1: required.
Exit 2 with 'COMPLETE-PARENT-CLAMP REFUSING: ...' on a refusal; the last line of a complete run is
'COMPLETE-PARENT-CLAMP done: ...' (the tier's stage requires and records it).
Self-contained (standard library, numpy in the calls; conform_noise.py is loaded by path from this directory): the child's
`exopipe` can be production's.
Usage: complete_parent_clamp.py <tenmin_complete_parent.py> <LST> <catalog_dir> <out_dir>
"""
import hashlib
import importlib.util
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))


def _conform_noise():
    spec = importlib.util.spec_from_file_location('exopipe3_conform_noise', os.path.join(HERE, 'conform_noise.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CN = _conform_noise()
Refused = CN.Refused
RULE = CN.CLAMP_RULE
RUNS = 4                                    # the script's verdict runs: the catalogued parents, then K = 5, 8, 10 x rms
P6 = [p for p in CN.PATCHES if p[0] == 'P6-table-elev-key']

# (name, old text, new text): the old text must occur EXACTLY ONCE in the script
PATCHES = [
    ('C1-table-segment',
     "compile(src[a:b], 'p3s2_conform.py[table+daytime]', 'exec')",
     "compile(__COMPLETE_PARENT__.segment(src, a, b), 'p3s2_conform.py[table+daytime]', 'exec')"),
    ('C2-segment-namespace',
     "    ns = dict(raw=raw, U=SH, f=f,",
     "    ns = dict(__CONFORM_NOISE__=__COMPLETE_PARENT__.verdict_run(), raw=raw, U=SH, f=f,"),
    ('C3-margin-orig',
     "    m0 = TI_FN(T, st, band, _orig_parents(LST, band), frms, bdeg, ra, de, elev=el, phase_centre=pc)\n",
     "    m0 = TI_FN(T, st, band, _orig_parents(LST, band), frms, bdeg, ra, de, elev=__COMPLETE_PARENT__.key(T, st, band, el), "
     "phase_centre=pc)\n"),
    ('C4-margin-k5',
     "    m5 = TI_FN(T, st, band, AUG[5.0][band], frms, bdeg, ra, de, elev=el, phase_centre=pc)\n",
     "    m5 = TI_FN(T, st, band, AUG[5.0][band], frms, bdeg, ra, de, elev=__COMPLETE_PARENT__.key(T, st, band, el), "
     "phase_centre=pc)\n"),
]
# in the script's code, comments left out: its two TI_FN calls and their two elevation arguments; conform_verdicts'
# definition and two calls (the 'orig' run, the loop over K); the segment compiled once and run once; no removals() call
CENSUS = {'TI_FN(': 2, 'elev=': 2, 'conform_verdicts(': 3, 'exec(SEG_TABLE': 1, 'SEG_TABLE': 2, '.removals': 0}


def patch(src):
    """The patched script text - REFUSES unless every patch's text occurs exactly once and the census holds."""
    bad = []
    for name, old, _new in PATCHES:
        n = src.count(old)
        if n != 1:
            bad.append(f'{name}: its text occurs {n} times (1 expected)')
    code = CN.code_text(src)
    for tok, want in CENSUS.items():
        n = code.count(tok)
        if n != want:
            bad.append(f'census {tok!r}: {n} occurrences ({want} expected)')
    if bad:
        raise Refused('the script is not the one the clamp was written for - ' + '; '.join(bad)
                      + ' - re-port lib/catalog/wraps/complete_parent_clamp.py - REFUSING')
    for _name, old, new in PATCHES:
        src = src.replace(old, new)
    return src


class Keys:
    """__COMPLETE_PARENT__ in the script's namespace."""

    def __init__(self, clamp):
        if clamp in (None, ''):
            raise Refused(f'{CN.CLAMP_ENV} is not set: the complete-parent verdicts need the conformance\'s band-key clamp '
                          f'(config catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG, ELEV_FLOOR_DEG; {RULE}) - REFUSING')
        cad, elev = os.environ.get('P3_CADENCE'), os.environ.get('P3_TABLE_ELEV')
        if cad != CN.CADENCE or elev != '1':
            raise Refused(f'P3_CADENCE={cad!r}, P3_TABLE_ELEV={elev!r}: the conformance runs its table step at '
                          f'{CN.CADENCE!r} with the elevation bands on (1), and the clamp acts only there - REFUSING')
        self.hook = CN.Hook('passthrough', clamp=clamp)
        self.segments, self.runs, self.margins, self.clamped = 0, 0, 0, []

    def segment(self, src, a, b):
        """The table segment src[a:b] of the conformance module with its 10-minute removals() call through the hook."""
        CN.patch(src)                       # the module is the version the conformance runner's patches were written for
        if len(P6) != 1:
            raise Refused(f'wraps/conform_noise.py holds {len(P6)} patches named P6-table-elev-key (1 expected) - REFUSING')
        _name, old, new = P6[0]
        seg = src[a:b]
        if seg.count(old) != 1:
            raise Refused(f'the table segment holds the 10-minute table call {seg.count(old)} times (1 expected): the '
                          f'verdicts would run without the band-key clamp - REFUSING')
        self.segments += 1
        return seg.replace(old, new)

    def verdict_run(self):
        self.runs += 1
        return self.hook

    def key(self, pct, stokes, band, el):
        """The band key of one TI_FN call: the formula elevations with [min, floor) deg at the lowest band's edge."""
        import numpy as np
        self.margins += 1
        lo, fl = self.hook.clamp
        edge = CN.lowest_edge(pct.ELEV_BANDS, fl)
        el = np.atleast_1d(np.asarray(el, float))
        fin = np.isfinite(el)
        low = fin & (el < lo)
        if low.any():
            raise Refused(f'{int(low.sum())} row(s) of ({stokes}, {band}) with a formula elevation below {lo:g} deg (lowest '
                          f'{float(el[low].min()):.3f} deg) in the margins: the conformance refuses them ({RULE}) - REFUSING')
        m = fin & (el < edge)
        self.clamped += [float(x) for x in el[m]]
        return np.where(m, edge, el)

    def finish(self, ns):
        """The done line - REFUSES when the script ended without the calls the clamp sits in."""
        n_raw, n_conf = len(ns.get('raw') or ()), len(ns.get('conf') or ())
        bad = []
        if self.segments != 1:
            bad.append(f'the table segment was compiled {self.segments} times (1 expected)')
        if self.runs != RUNS:
            bad.append(f'{self.runs} verdict runs ({RUNS} expected)')
        if (n_raw > 0) != (self.hook.key_calls > 0) or self.hook.key_calls % RUNS:
            bad.append(f'{self.hook.key_calls} table calls through the clamp for {n_raw} rows in {RUNS} runs')
        if (n_conf > 0) != (self.margins > 0) or self.margins % 2:
            bad.append(f'{self.margins} margin calls through the clamp for {n_conf} conformant rows')
        if bad:
            raise Refused('the script ended without its clamped table steps - ' + '; '.join(bad) + ' - REFUSING')
        lo, fl = self.hook.clamp
        c = self.hook.clamped + self.clamped
        return (f'{len(self.hook.clamped)} row(s) of {self.hook.key_calls} table call(s) in {RUNS} verdict runs and '
                f'{len(self.clamped)} row(s) of {self.margins} margin call(s) keyed at the lowest band ([{lo:g}, {fl:g}) deg '
                f'formula elevation' + (f', {min(c):.3f}-{max(c):.3f} deg' if c else '') + f'; {RULE})')


def run(script, args, clamp):
    """Run the patched script as __main__ (its file name, its directory first on sys.path, sys.argv = [script] + args)."""
    script = os.path.abspath(script)
    with open(script) as f:
        src = f.read()
    patched = patch(src)
    keys = Keys(clamp)
    mod = types.ModuleType('__main__')
    mod.__file__ = script
    mod.__dict__['__COMPLETE_PARENT__'] = keys
    mod.__dict__['__builtins__'] = __builtins__
    sys.path[:] = [os.path.dirname(script)] + [p for p in sys.path if os.path.abspath(p or '.') != HERE]
    sys.argv = [script] + list(args)
    sys.modules['__main__'] = mod
    print(f'COMPLETE-PARENT-CLAMP start: {script} sha1 {hashlib.sha1(src.encode()).hexdigest()}; patch '
          f'{",".join(p[0] for p in PATCHES)}; {CN.CLAMP_ENV}={clamp}', flush=True)
    exec(compile(patched, script, 'exec'), mod.__dict__)
    print(f'COMPLETE-PARENT-CLAMP done: {keys.finish(mod.__dict__)}', flush=True)


def main(argv):
    if len(argv) != 5:
        sys.exit('usage: complete_parent_clamp.py <tenmin_complete_parent.py> <LST> <catalog_dir> <out_dir>  '
                 f'(env {CN.CLAMP_ENV})')
    try:
        run(argv[1], argv[2:], os.environ.get(CN.CLAMP_ENV))
    except Refused as e:
        print(f'COMPLETE-PARENT-CLAMP REFUSING: {e}', flush=True)
        sys.exit(2)


if __name__ == '__main__':
    main(sys.argv)
