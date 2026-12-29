"""The link between a leave-one-out (LOO) master and its parent master: the one rule the masters' T3 (deep_verify.t3), the
search's LOO gate as frames previews it (deep_cells.preview, D-G16) and the dewarp step's MDWSTAT gate (G-R5) call.

A LOO master <date>_<S>_loo_<taper>_<robust><tokens>_<band>.fits (coadd._LOO_RE) is the parent master
<S>_deep_<taper>_<robust><tokens>_<band>.fits with the night <date> left out. The masters build writes LOO masters of two
parents only, I Taper R-0.75 and V Taper R0 (coadd.py write_loo_masters calls), and only for a stack of N nights with
N in masters_build.LOO_N_RANGE (R-LOO-THRESHOLD-CORRECTED, R-LOO-PER-STOKES-RATIFIED): ``needed``; the masters' count test
(lib/masters/tests.py loo_master.count_per_stokes) wants exactly N of them per Stokes then and none otherwise: ``expected``
(G-R5 applies the same count). Each carries LOOEXCL = the night left out, NCOADD = the parent's - 1 and PARENTDG = the
parent's CONSTDIG (coadd.py, since 2026-09-09).

The parts of the rule, each a function of the two primary headers (any mapping with .get):
  digest_stale    the search engine's rule (lib/search/deep_search.py, the LOO gate of _loo_masters; D-G16): a LOO
                  master whose PARENTDG and its parent's CONSTDIG are both present and differ is a stale derivative; one
                  without PARENTDG (a build before PARENTDG) is one when its COADDOP differs from the parent's
  digest_problem  digest_stale as a problem line (legacy=True: the search's rule); legacy=False is T3's own form, the raw
                  equality PARENTDG == the parent's CONSTDIG (check_rebuild.py:77), which a fresh build always meets
  version_differs the flux-scale version of the co-adds, card HRSCVER (coadd_numbers.CARD_VER: one number per LST hour and band
                  in the pixels). PARENTDG and CONSTDIG name the nights, not the pixels: they are equal between a LOO master of
                  one version and a parent of another, so digest_stale and digest_problem (both forms) compare it as well; no
                  card = the co-adds of 2026-09/10
  ncoadd_problem  T3's NCOADD rule: the LOO master's NCOADD is its parent's - 1
  looexcl_problem LOOEXCL is the night the name leaves out (the masters' loo_master test, the Release 1 header repair)
  link_problems   the rule G-R5 applies: digest_problem (the search's), ncoadd_problem and looexcl_problem
  scale_mix       the same version for EVERY product a step combines with a Master - a night's residual or epoch image, another
                  Stokes' or band's Master, a stored noise map: the refusal line, or None; refuse_mix raises it
Every function but these two (they read the headers they are not handed) is pure; each caller keeps its own verdict and wording
(tests/test_dewarp_loo_mdwstat.py checks that T3's and D-G16's verdicts are those of their earlier inline code on every
combination of the cards; tests/test_coadd_scale_guard.py: scale_mix at every place that calls it)."""

PARENTS = {'I': 'I_deep_Taper_R075', 'V': 'V_deep_Taper_R0'}     # coadd.py: write_loo_masters of the I and V finals


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def n_range():
    """(lo, hi): the stacks that get LOO masters (masters_build.LOO_N_RANGE, nights per Stokes)."""
    lo, hi = _cfg().masters_build.LOO_N_RANGE
    return lo, hi


def needed(n):
    """True when a parent of NCOADD ``n`` must have LOO masters (lo <= n <= hi, masters_build.LOO_N_RANGE; as T3 and the
    masters' count test compare it - a non-number raises, as there)."""
    lo, hi = n_range()
    return lo <= n <= hi


def expected(n):
    """The number of LOO masters a parent of NCOADD ``n`` (an int) must have: ``n`` when ``needed(n)``, else 0 - the masters'
    count test (lib/masters/tests.py loo_master.count_per_stokes, R-LOO-PER-STOKES-RATIFIED), which calls this."""
    return n if needed(n) else 0


def parse(name):
    """coadd._LOO_RE's groups of a LOO master's file name, or None."""
    from exopipe.phase3.lib.masters.coadd import _LOO_RE
    m = _LOO_RE.match(name)
    return m.groupdict() if m else None


def parent_name(name):
    """The file name of the parent master of the LOO master ``name`` (same Stokes, taper, robust weighting, tokens and band),
    or None when ``name`` is not a LOO master's."""
    g = parse(name)
    if g is None:
        return None
    return f"{g['st']}_deep_{g['taper']}_{g['rob']}{g['sh'] or ''}{g['md'] or ''}_{g['fl']}.fits"


def scale_version(h):
    """The flux-scale version a co-add's pixels carry (card HRSCVER), '' for the co-adds made before it."""
    return str(h.get('HRSCVER') or '').strip()


def version_differs(lh, ph):
    """None, or (the LOO master's flux-scale version, its parent's) when they differ: other pixels under the same nights."""
    a, b = scale_version(lh), scale_version(ph)
    return None if a == b else (a, b)


def _version_name(v):
    return repr(v) if v else "'installed' (no HRSCVER)"


def scale_mix(master, mh, products):
    """None, or why ``products`` must not be combined with the Master ``master`` (a path; ``mh`` its header, None: read here): the
    pixels of one of them carry another flux-scale version (scale_version). ``products``: paths, or (path, header) pairs."""
    from exopipe.phase3.core.record import fits_primary_cards
    want, bad = scale_version(fits_primary_cards(master, continued=True) if mh is None else mh), {}
    for p in products:
        p, h = p if isinstance(p, tuple) else (p, fits_primary_cards(p, continued=True))
        if scale_version(h) != want:
            bad.setdefault(scale_version(h), []).append(p)
    if not bad:
        return None
    return (f'two flux scales: the Master is of version {_version_name(want)} ({master}), '
            + '; '.join(f'{len(ps)} file(s) of version {_version_name(v)} ({", ".join(ps[:4])}{", ..." if len(ps) > 4 else ""})'
                        for v, ps in sorted(bad.items())))


def refuse_mix(who, master, mh, products):
    """RuntimeError when scale_mix finds two flux scales; ``who`` names the cell."""
    why = scale_mix(master, mh, products)
    if why:
        raise RuntimeError(f'{who}: {why} - REFUSING')


def digest_stale(lh, ph):
    """The search engine's LOO rule (D-G16): None when the LOO master (header ``lh``) is a current derivative of its parent
    (header ``ph``), else ('PARENTDG', parentdg, constdig), ('COADDOP', the LOO's COADDOP, the parent's) or ('HRSCVER', the
    LOO's flux-scale version, the parent's)."""
    pd = str(lh.get('PARENTDG', '') or '')
    cd = str(ph.get('CONSTDIG', '') or '')
    if pd and cd and pd != cd:
        return ('PARENTDG', pd, cd)
    if not pd and lh.get('COADDOP') != ph.get('COADDOP'):
        return ('COADDOP', lh.get('COADDOP'), ph.get('COADDOP'))
    v = version_differs(lh, ph)
    return ('HRSCVER',) + v if v else None


def digest_problem(lh, ph, legacy=True):
    """None, or why the LOO master is not its parent's by the digest. ``legacy`` True: digest_stale (the search's rule; a
    LOO master without PARENTDG is judged by COADDOP); False: T3's raw equality PARENTDG == the parent's CONSTDIG."""
    if not legacy:
        if lh.get('PARENTDG') != ph.get('CONSTDIG'):
            return f"PARENTDG {lh.get('PARENTDG')!r} is not the parent's CONSTDIG {ph.get('CONSTDIG')!r}"
        v = version_differs(lh, ph)
        return f"HRSCVER {v[0]!r} is not the parent's {v[1]!r}: another flux scale" if v else None
    s = digest_stale(lh, ph)
    if s is None:
        return None
    if s[0] == 'PARENTDG':
        return f'PARENTDG {s[1]!r} is not the parent\'s CONSTDIG {s[2]!r}: a stale derivative (the search refuses it, D-G16)'
    if s[0] == 'HRSCVER':
        return f"HRSCVER {s[1]!r} is not the parent's {s[2]!r}: another flux scale (the search refuses it, D-G16)"
    return (f'no PARENTDG, and COADDOP {s[1]!r} is not the parent\'s {s[2]!r}: a stale derivative (the search refuses it, '
            f'D-G16)')


def ncoadd_problem(lh, ph):
    """None, or why the LOO master's NCOADD is not its parent's - 1 (T3; a parent without NCOADD raises TypeError, as T3)."""
    if lh.get('NCOADD') != ph.get('NCOADD') - 1:
        return f"NCOADD {lh.get('NCOADD')!r} is not the parent's NCOADD {ph.get('NCOADD')!r} - 1"
    return None


def looexcl_problem(lh, date):
    """None, or why LOOEXCL is not the night ``date`` the LOO master's name leaves out."""
    if str(lh.get('LOOEXCL', '') or '') != date:
        return f"LOOEXCL {lh.get('LOOEXCL')!r} is not the night {date} its name leaves out"
    return None


def link_problems(lh, ph, date):
    """The rule G-R5 applies to one LOO master (header ``lh``, the night ``date`` of its name) and its parent (``ph``): the
    search's digest rule, T3's NCOADD rule and LOOEXCL. A parent without an integer NCOADD is a problem here (the rule
    cannot be evaluated). Returns the problem lines ([] = linked)."""
    out = []
    d = digest_problem(lh, ph, legacy=True)
    if d:
        out.append(d)
    n = ph.get('NCOADD')
    if not isinstance(n, int) or isinstance(n, bool):
        out.append(f'the parent carries no integer NCOADD ({n!r}): the NCOADD rule cannot be evaluated')
    else:
        d = ncoadd_problem(lh, ph)
        if d:
            out.append(d)
    d = looexcl_problem(lh, date)
    if d:
        out.append(d)
    return out
