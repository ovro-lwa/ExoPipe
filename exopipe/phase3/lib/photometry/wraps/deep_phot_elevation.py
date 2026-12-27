"""Production's deep forced-photometry engine (exopipe_ops deep_forced_phot.py, in place) with the ruled elevation limit and
Sun limits.

    python deep_phot_elevation.py <deep_forced_phot.py> <limit Stokes I, deg> <limit Stokes V, deg> <refuse|admit> \\
                                  <frames.csv> <shard> <nshards> <out_dir>

WHY (Gregg 2026-12-25, "Yes"): the deep forced photometry measures a target, a ring control or a blank-sky position when it is
at least 20.0 deg above the horizon, in both Stokes, at its exact elevation at the frame's own mid-time. The engine's literals
are 20.0 deg in Stokes I and 19.5 deg in Stokes V, and its elevation is the spherical formula of the J2000 position at the
frame's sidereal time: no precession, up to 0.4 deg from the exact one.

WHAT CHANGES, in this process only: the limits are the two arguments (config photometry_measure.MIN_ELEVATION_DEG), and
`elev` is core/astrometry.elevation_exact_deg (AltAz at the observatory, no refraction) at the frame's MJD-MID, in its three
uses and in the column `elev` of the target rows. Everything else of the engine runs as it is: the elevation in the
position error of a radio position (deep_forced_radio) stays the formula's, which its error model was measured with.

THE SUN LIMITS (Gregg 2026-12-27): the engine refuses an image in daytime, and one in twilight only in a band the solar audit
marks QUARANTINE. An image it admits is refused also when exopipe/common/sun_limits.py puts it outside the limits, in every
band; the argument refuse|admit (config catalog_conform.SUN_HOUR_PARTLY_OUTSIDE) says what becomes of an hour of which only a
part lies outside.

REFUSES (exit 2, 'DEEP-PHOT-ELEVATION REFUSING: ...'): a replaced line does not occur exactly once, or `elev(` or `MIN_EL` is
named anywhere else in the engine's code (comments left out).

Machine lines (stdout): 'DEEP-PHOT-ELEVATION start: ...' before the engine runs, 'DEEP-PHOT-ELEVATION done: ...' after it.

Stdlib only at import, and core/astrometry and common/sun_limits loaded from their files in this tree: the child's `exopipe` is
production's."""
import hashlib
import importlib.util
import io
import os
import sys
import tokenize
import types

REPLACED = (          # (the engine's text, the text that runs)
    ("MIN_EL = {'I': 20.0, 'V': 19.5}\n", "MIN_EL = EXOPIPE3_MIN_EL\n"),
    ("def elev(ra, dec, lst):\n"
     "    ha = np.radians(lst - np.asarray(ra)); d = np.radians(np.asarray(dec))\n"
     "    return np.degrees(np.arcsin(np.sin(d) * math.sin(LAT) + np.cos(d) * math.cos(LAT) * np.cos(ha)))\n",
     "elev = EXOPIPE3_ELEVATION\n"),
    ("el = elev(T_ra, T_dec, lstd); vis = np.where(el >= MIN_EL[S])[0]\n",
     "el = elev(T_ra, T_dec, mjd); vis = np.where(el >= MIN_EL[S])[0]\n"),
    ("& (elev(cra, cdec, lstd) >= MIN_EL[S])\n", "& (elev(cra, cdec, mjd) >= MIN_EL[S])\n"),
    ("(elev(bra, bdec, lstd) >= MIN_EL[S]) &", "(elev(bra, bdec, mjd) >= MIN_EL[S]) &"),
    ("        return f'twilight in a solar-audit QUARANTINE band (Sun to {el.max():.1f} deg)'\n    return ''\n",
     "        return f'twilight in a solar-audit QUARANTINE band (Sun to {el.max():.1f} deg)'\n"
     "    return EXOPIPE3_SUN_LIMITS(h['DATE-OBS'], h['DATE-END'])\n"))
CENSUS = {'elev(': 4, 'MIN_EL': 4}       # the definition and its three uses, each


class Refused(RuntimeError):
    pass


def code_text(src):
    """The source with every comment taken out (as wraps/merge_tenmin.code_text: a `#` inside a string is no comment)."""
    lines = io.StringIO(src).readlines()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                ln = lines[row - 1]
                lines[row - 1] = ln[:col] + ('\n' if ln.endswith('\n') else '')
    except (tokenize.TokenError, SyntaxError) as e:
        raise Refused('the engine does not tokenize (%s)' % e)
    return ''.join(lines)


def patch(src):
    """The engine's source with the lines of REPLACED replaced; Refused unless each occurs once and the census holds."""
    bad = ['%r occurs %d times (once expected)' % (old.split('\n')[0], src.count(old)) for old, _ in REPLACED if src.count(old) != 1]
    code = code_text(src)
    bad += ['%r occurs %d times in the code (%d expected)' % (tok, code.count(tok), n) for tok, n in sorted(CENSUS.items())
            if code.count(tok) != n]
    if bad:
        raise Refused('the engine is not the one this patch was written for - ' + '; '.join(bad)
                      + ' - check lib/photometry/wraps/deep_phot_elevation.py again')
    for old, new in REPLACED:
        src = src.replace(old, new)
    return src


def of_this_tree(*path):
    """The module exopipe/<path> of THIS tree, from its file."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4, *path)
    spec = importlib.util.spec_from_file_location('exopipe3_%s_standalone' % path[-1][:-3], os.path.normpath(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def exact(A):
    """The function that replaces the engine's elev: (RA deg, Dec deg, MJD UTC) -> exact elevation (deg, array)."""
    return lambda ra, dec, mjd: A.elevation_exact_deg(ra, dec, (float(mjd) - 40587.0) * 86400.0)


def sun_limits(partly):
    """What the engine's day_verdict returns for an image it admits: (DATE-OBS, DATE-END) -> '' or the words of the refusal."""
    S = of_this_tree('common', 'sun_limits.py')
    if partly not in S.PARTLY:
        raise Refused('an hour partly outside the Sun limits: %r is not one of %s' % (partly, S.PARTLY))
    return lambda start, end: S.refusals([start], [end], partly)[0]


def run(engine, floor, partly, args):
    """Run the patched engine as __main__ (its file name, its directory first on sys.path, sys.argv = [engine] + args)."""
    engine = os.path.abspath(engine)
    with open(engine) as f:
        src = f.read()
    patched = patch(src)
    print('DEEP-PHOT-ELEVATION start: %s sha1 %s, exact elevation, limit Stokes I %g deg, Stokes V %g deg; Sun limits in every band, '
          'an hour partly outside: %s' % (engine, hashlib.sha1(src.encode()).hexdigest(), floor['I'], floor['V'], partly), flush=True)
    mod = types.ModuleType('__main__')
    mod.__file__ = engine
    mod.__dict__.update(__builtins__=__builtins__, EXOPIPE3_MIN_EL=floor, EXOPIPE3_SUN_LIMITS=sun_limits(partly),
                        EXOPIPE3_ELEVATION=exact(of_this_tree('phase3', 'core', 'astrometry.py')))
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.path.dirname(engine)] + [p for p in sys.path if os.path.abspath(p or '.') != here]
    sys.argv = [engine] + list(args)
    sys.modules['__main__'] = mod
    exec(compile(patched, engine, 'exec'), mod.__dict__)


def main(argv):
    if len(argv) != 9:
        sys.exit('usage: deep_phot_elevation.py <deep_forced_phot.py> <limit I> <limit V> <refuse|admit> <frames.csv> <shard> '
                 '<nshards> <out_dir>')
    try:
        run(argv[1], {'I': float(argv[2]), 'V': float(argv[3])}, argv[4], argv[5:])
        print('DEEP-PHOT-ELEVATION done', flush=True)
    except Refused as e:
        print('DEEP-PHOT-ELEVATION REFUSING: %s' % e, flush=True)
        sys.exit(2)


if __name__ == '__main__':
    main(sys.argv)
