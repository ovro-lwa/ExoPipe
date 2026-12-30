"""D-ADMIT (a) slice 6: the deep search with a cell's admitted nights (plan/wave2/DADMIT_DESIGN.md "Slices 5 and 6 as they will
be written"; ruling R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32 "E15 accepts admitted nights"; Gregg
2026-10-14: an admitted night's own candidates are judged against the cell's searched nights plus that night).

One rule: every population the search computes - a median, a MAD, the sigma stack - is the cell's own, computed exactly as
today over the nights of its record; an admitted night is tested against those populations and never joins one, and its own
candidates are judged against a sigma stack of the cell's searched nights plus itself. A member's result therefore never
changes because a night was admitted, and nights admitted together or one after another are each judged as if alone.

The engine (lib/search/deep_search.run_deep_cell, a moved production module) calls these helpers from marked WAVE2 D-ADMIT
lines; under production's reading ('absent', the parity values) nights() is empty and every helper returns today's values.
Deep cadence only: the 10-minute tier admits through the deep record once agreed with the snapshot / sub-LST chat.

verify_master is the ONE membership verification of a cell's master for the deep search - the search step's preflight (gate E3)
and the engine's membership gate call it - read with the admitted nights and with the 18 MHz carve-out (master_held_18).
"""
import os

POLICY_ENV = 'EXOPIPE3_ADMITTED_NIGHTS'
MASTER_18_ENV = 'EXOPIPE3_MASTER_HELD_18MHZ'   # search_detect.MASTER_HELD_18MHZ as the step hands it to an engine child
MASTER_18 = ('keep', 'refuse')


def policy():
    """masters_admit.ADMITTED_NIGHTS as the search step passed it (EXOPIPE3_ADMITTED_NIGHTS: deep_step.engine_env); a process
    no step started reads the config. An unknown value refuses (admit.admitted_policy)."""
    from exopipe.phase3.lib.masters import admit as A
    v = os.environ.get(POLICY_ENV)
    return A.admitted_policy(v)


def master_held_18(value=None):
    """search_detect.MASTER_HELD_18MHZ - ``value`` checked, else, in an engine child, as its step passed it (EXOPIPE3_MASTER_HELD_18MHZ:
    deep_step.engine_env, lib/frames/deep_engine.child_env), else (a process no step started) the config. A step reads its own config
    value through step_held_18, never the variable. 'keep' (the default,
    ruled: Gregg 2026-10-17 R-GREGG-20261017-18MHZ-CARVEOUT-MEANS-RED-FROM-4 "Red can be built without 18 MHz ... This is the only
    allowed case where wideband data can be built without a full 5-subband set", IMPL-R-GREGG-20261017-18MHZ-ENFORCE-GOING-FORWARD
    "enforce going forward, no rebuild now", 2026-10-23 "The one exception to the exclusion rule is 18 MHz"): an EXISTING Red /
    Full master night whose only finding is that it holds its excluded 18 MHz is reported and kept until the master's next rebuild -
    never a violation, never a refusal. 'refuse' (production, the parity value): it is a membership violation and the search refuses
    the cell. An unknown value REFUSES (RuntimeError: an engine child maps it to a refusal)."""
    if value is None:
        value = os.environ.get(MASTER_18_ENV)
        if value is None:
            from exopipe.phase3.config import CFG
            value = CFG.search_detect.MASTER_HELD_18MHZ
    if value not in MASTER_18:
        raise RuntimeError(f'search_detect.MASTER_HELD_18MHZ = {value!r} is not one of {MASTER_18} - REFUSING')
    return value


def step_held_18(cfg_value):
    """The value a STEP judges with and hands to its engine children: its own config value ``cfg_value`` (search_detect.
    MASTER_HELD_18MHZ, checked). The variable EXOPIPE3_MASTER_HELD_18MHZ only ever carries that value to a child; one INHERITED by
    the step that differs REFUSES (RuntimeError) - the step's preflight and its engine would judge one master by two rules."""
    v = master_held_18(cfg_value)
    inh = os.environ.get(MASTER_18_ENV)
    if inh is not None and inh != v:
        raise RuntimeError(f'{MASTER_18_ENV}={inh!r} is inherited, but search_detect.MASTER_HELD_18MHZ is {v!r}: the variable only '
                           f'carries the step\'s own config value to an engine child - unset it or --set the key - REFUSING')
    return v


def verify_master(base, policy=None, held_18=None):
    """(violations, reports) of the membership rulings for the master of the cell ``base`` as the deep search judges it - the ONE
    call of the search step's preflight (gate E3, ``held_18`` = its config value, step_held_18) and of the engine's membership gate
    (``held_18`` None: master_held_18(), the value its step passed): lib/masters/admit.verify (membership.verify read with the
    admitted nights, ``policy`` as admit.membership takes it) with, under 'keep', an existing master's nights holding their
    excluded 18 MHz kept until the next rebuild (admit.keep_held_18).
    Why the search keeps such a night for ANY installed master, whatever its build date, while install verifies new builds
    strictly (install.MASTER_HELD_18MHZ_BUILT_BEFORE = 2026-10-17T19:58:24Z, production exopipe 3ee1918): Gregg's rulings keep it in
    an EXISTING master until that master's next rebuild ("enforce going forward, no rebuild now", IMPL-R-GREGG-20261017-18MHZ-
    ENFORCE-GOING-FORWARD; 2026-10-23 "The one exception to the exclusion rule is 18 MHz"). The enforcement acts at build time:
    since 3ee1918 the co-add's night admission refuses a Red / Full night whose image holds its excluded 18 MHz, and install
    verifies a post-enforcement build strictly. An installed master built after the enforcement can therefore hold such a night
    only when the night's 18 MHz exclusion was added after its build - an existing master, which is kept. One rule: verification
    of an existing master keeps; the admission of a new build is strict."""
    from exopipe.phase3.lib.masters import admit as A
    return A.verify(base, policy=policy, keep_18=master_held_18(held_18) == 'keep')


def nights(base, scope, cadence='deep'):
    """({date: admissions.csv row} the search accepts, {date: why} refused) for the cell ``base``: under 'admitted' (deep
    cadence) the nights admitted into the cell's master (admit.admitted_rows) whose every product in subtracted/ carries
    ADMITTED and ADMITREF = the master's CONSTDIG (cut to the card's 32 characters) and the master's flux-scale version
    (loo_link.scale_mix) - a product without them is not the admission's, and the night is refused from the search (E15).
    ({}, {}) otherwise."""
    from astropy.io import fits
    from exopipe.phase3.lib.masters import admit as A, loo_link
    if cadence != 'deep' or policy() != 'admitted':
        return {}, {}
    rows = A.admitted_rows(base)
    if not rows:
        return {}, {}
    cdg = A.master_identity(base)[0][:32]
    mp = A.master_path(base)
    mh = fits.getheader(mp) if os.path.exists(mp) else {}
    ok, bad = {}, {}
    for d, r in rows.items():
        why = []
        for st in ('I', 'V'):
            p = os.path.join(base, 'subtracted', f'{d}_{st}_sub_{scope}.fits')
            if not os.path.exists(p):
                if st == 'I':
                    why.append('no I product')
                continue
            try:
                h = fits.getheader(p)
            except Exception as e:                   # an unreadable product refuses its night, not the cell (eighth review)
                why.append(f'{st} product unreadable ({type(e).__name__}: {e})'[:200])
                continue
            if h.get('ADMITTED') is not True or str(h.get('ADMITREF') or '') != cdg:
                why.append(f'{st} product without the admission\'s cards (ADMITTED {h.get("ADMITTED")!r}, ADMITREF '
                           f'{h.get("ADMITREF")!r}, master {cdg!r})')
            mix = loo_link.scale_mix(mp, mh, [(p, h)])
            if mix:
                why.append(mix)
        if why:
            bad[d] = 'admitted night: ' + '; '.join(why)
        else:
            ok[d] = r
    return ok, bad


def same_state_v(adm):
    """The admitted nights whose V image the B-03 same-state rule refused (admissions.csv v_products): no V product by rule
    - the V search skips the night and the I search keeps it, as for a member with its refusals_input.csv row (eighth
    review: E15 refused such a night from both searches). Likewise a night whose Stokes V waits (core/v_state.py)."""
    from exopipe.phase3.core import v_state as VS
    return {d for d, r in adm.items() if str(r.get('v_products') or '').startswith('refused (B-03 same-state)')
            or VS.is_waiting(r.get('v_products'))}


def bare_v(adm):
    """The admitted nights whose Stokes V was taken with nothing subtracted (core/v_state.py): searched, without a stage-1 V rms - it is
    measured against a V Master of the night's calibration, which does not exist yet -, so the V search tier does not judge them."""
    from exopipe.phase3.core import v_state as VS
    return {d for d, r in adm.items() if VS.is_bare(r.get('v_products'))}


def waiting_v(base, dates):
    """Why the Stokes V search of every night of ``dates`` waits in the cell ``base`` (its admission's words, core/v_state.py), or
    None when one of them is to be searched (or to be judged by the search itself)."""
    from exopipe.phase3.lib.masters import admit_stages as AS
    rows = AS.v_waiting(base) if dates else {}
    return '; '.join(rows[d]['v_products'] for d in dates) if dates and all(d in rows for d in dates) else None


def gate_failures(adm):
    """(night-image FAIL dates, epoch FAIL dates) of the admitted nights from their admissions.csv verdicts - E10 / E11's
    rule for the build's records (a FAIL refuses) applied to the record of a night those do not hold. A night with products
    passed both; the gate reads them, so it is applied, not implied."""
    ng = {d for d, r in adm.items() if r.get('night_image') == 'FAIL'}
    eg = {d for d, r in adm.items() if r.get('epoch_gate') == 'FAIL'}
    return ng, eg


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def values(adm, col):
    """{date: float} of an admissions.csv column over the admitted nights (blank or unreadable: absent - the gate's own
    unmeasured rule applies)."""
    out = {}
    for d, r in adm.items():
        v = _num(r.get(col))
        if v is not None:
            out[d] = v
    return out


def without(dates, adm):
    """``dates`` without the admitted nights (the population a median is taken over)."""
    return [d for d in dates if d not in adm]


def only(resids, keep):
    """``resids`` (date -> residual, or a streaming loader mapping) restricted to the dates ``keep``: the same mapping when
    it holds no other date (production's call is unchanged), else a new mapping of the same kind holding the same entries
    (a streaming mapping keeps its loaders - nothing is loaded here)."""
    keep = set(keep)
    if set(dict.keys(resids)) <= keep:
        return resids
    out = type(resids)()
    for d in dict.keys(resids):
        if d in keep:
            dict.__setitem__(out, d, dict.__getitem__(resids, d))
    return out


def residual_dates(dates, pop, adm):
    """The nights whose residuals the engine builds: ``dates`` (the nights it searches, the same list when no admitted night
    is among them) - and, when an admitted night is, also the cell's searched nights ``pop`` its own sigma stack needs (in
    bulk mode they are among ``dates`` already; an incremental run searches the admitted nights only)."""
    if not any(d in adm for d in dates):
        return dates
    have = set(dates)
    return list(dates) + [d for d in pop if d not in have]


def stacks(dates, pop, adm, resids, build, write, tag=''):
    """{date: sigma stack} for each admitted night searched (in ``dates``, with a residual): ``build`` (the engine's
    _sigma_stack) over the residuals of the cell's searched nights ``pop`` plus the night itself, never another admitted
    night (Gregg 2026-10-14; the result does not depend on the order of admission); each written by ``write(stack, date)``
    and its nights printed (the engine log). A stack the builder cannot make (too few nights) is None, as the cell's own
    would be. {} when no admitted night is searched."""
    out = {}
    base = [p for p in pop if p in resids and p not in adm]
    for a in dates:
        if a in adm and a in resids:
            s = build(only(resids, base + [a]))
            write(s, a)
            out[a] = s
            print(f'  {tag}: admitted night {a}: own sigma stack over {len(base)} of the cell\'s searched nights + itself'
                  f'{"" if s is not None else " - too few nights, none made (as for the cell)"}: {",".join(base)}',
                  flush=True)
    return out
