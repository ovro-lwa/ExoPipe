"""The Stokes V calibration state of an image, and whether a night's Stokes V is searched without a co-add or waits for one.

A night calibrated with a new X-Y phase curve, or with leakage tables, has another Stokes V than the nights before it. A search that
subtracts a multi-night Stokes V co-add of the earlier state would find the difference of the tables. The one-hour search subtracts
the V Master (and judges a night by its residual against the provisional one) and the 10-minute search the window's V Master: until
co-adds of the night's own state are installed, both search such a night with NOTHING subtracted (config masters_admit.V_OTHER_STATE
'none'; RULE-20261230-GREGG-NO-SUBTRACTION-OF-THE-EXISTING-STOKES-V-COADDS-FROM-V2-NIGHTS), or wait for them ('wait', the rule of
2026-12-28). The 10-second and 1-minute searches subtract their own hour's median, and Stokes I has no such state: neither changes.

NOTHING SUBTRACTED: the night's V residuals are its own images, and say so: card VCOADD = 'none' (bare; every later reader asks
the product, not the co-adds installed by then) and, one-hour, the admissions.csv v_products entry 'admitted, nothing subtracted (...)'.

STATE = (curve, tables, leakage), from three header cards:
  XYCURVE   name of the X-Y phase curve; no card = 'fixed', the one old table
  LEAKCOR   T when the calibration took the leakage out of the visibilities ('corrected'); no card or F = 'fixed'
  LEAKVER   version of the leakage map taken out of the image (phase2/v_leakage.py, masters/coadd_numbers.py); no card = 'none'
of_cards is the only reader of these cards. A header that cannot be read, or a card of another type, REFUSES (V-STATE): never a guess.
A co-add carries the state of its nights (stamp); nights of two states in one V co-add REFUSE.

WAITING is a unit status of its own ('waiting', record.Waiting, code V-WAIT): not done, not refused, not without input."""
import collections
import glob
import json
import os

from exopipe.phase3.core.record import Refusal

State = collections.namedtuple('State', 'curve tables leakage')
FIXED = State('fixed', 'fixed', 'none')
CARDS = ('XYCURVE', 'LEAKCOR', 'LEAKVER')
CODE = 'V-WAIT'
GATE = 'V-STATE'
WAITING = 'waiting'                 # the unit status, and the first word of an admissions.csv v_products entry that waits
VCOADD, NONE = 'VCOADD', 'none'     # the card of a V residual made without a co-add, and its one value
BARE_CARD = (NONE, 'no Stokes V co-add subtracted')
BARE = 'admitted, nothing subtracted'                # how the admissions.csv v_products entry of such a night begins
POLICIES = (NONE, 'wait')           # masters_admit.V_OTHER_STATE


def of_cards(cards, name):
    """The State of the header ``cards`` (a dict or astropy Header) of the image ``name``."""
    if not cards:
        raise Refusal(f'{GATE}: {name}: its header cannot be read, so its Stokes V calibration is not known')
    curve, corrected, version = cards.get('XYCURVE', 'fixed'), cards.get('LEAKCOR', False), cards.get('LEAKVER', 'none')
    for key, v in (('XYCURVE', curve), ('LEAKVER', version)):
        if not isinstance(v, str) or not v.strip():
            raise Refusal(f'{GATE}: {name}: card {key} = {v!r} is not a name')
    if corrected is not True and corrected is not False:
        raise Refusal(f'{GATE}: {name}: card LEAKCOR = {corrected!r} is not T or F')
    return State(curve.strip(), 'corrected' if corrected else 'fixed', version.strip())


def of_file(path):
    """The State of the FITS image ``path`` (its primary header only). An empty, cut or foreign file REFUSES."""
    from astropy.io import fits
    try:
        return of_cards(fits.getheader(path, memmap=False), path)           # (raises on a header without its END card)
    except (OSError, fits.VerifyError) as e:
        raise Refusal(f'{GATE}: {path}: its header cannot be read ({e}), so its Stokes V calibration is not known')


def of_all(states, what):
    """The one State of ``states`` {name: State}; two states in ``what`` REFUSE."""
    found = collections.defaultdict(list)
    for name, s in sorted(states.items()):
        found[s].append(name)
    if len(found) != 1:
        raise Refusal(f'{GATE}: {what}: ' + ('no image to take the Stokes V calibration from' if not found else
                      'images of different Stokes V calibration: ' + '; '.join(
                          f'{text(s)}: {len(n)} image(s), {", ".join(n[:2])}{" ..." if len(n) > 2 else ""}' for s, n in sorted(found.items()))))
    return next(iter(found))


def of_cube(path):
    """The State of a snapshot cube: that of the own header of every frame with an image (FRAME_TABLE), which must be one."""
    from astropy.io import fits
    from exopipe.phase3.lib.search.stack_frequency import _frame_table
    try:
        _prim, names, headers, blank = _frame_table(path)
    except (OSError, KeyError, ValueError) as e:
        raise Refusal(f'{GATE}: {path}: its frames\' headers cannot be read ({e})')
    return of_all({n: of_cards(fits.Header.fromstring(x, sep='\n'), f'{path} frame {n}')
                   for n, x, b in zip(names, headers, blank) if not b}, path)


def cards_of(state):
    """[(card, value, comment)] a product of ``state`` carries: none for the old fixed state, whose products stay as they were."""
    out = []
    if state.curve != FIXED.curve:
        out.append(('XYCURVE', state.curve, 'X-Y phase curve of the calibration'))
    if state.tables != FIXED.tables:
        out.append(('LEAKCOR', True, 'leakage taken out of the visibilities'))
    if state.leakage != FIXED.leakage:
        out.append(('LEAKVER', state.leakage, 'I to V leakage map taken out'))
    return out


def stamp(path, state):
    """Make the product ``path`` of this run say ``state``: its cards are those of its nights, not of the image its header was copied
    from. A product that says it already is not touched."""
    if of_file(path) != state:
        from astropy.io import fits
        with fits.open(path, mode='update', memmap=False) as h:
            for key in CARDS:
                h[0].header.remove(key, ignore_missing=True)
            for key, value, comment in cards_of(state):
                h[0].header[key] = (value, comment)


def takes_none(value=None):
    """True when a night of another state than the installed V co-adds is taken with nothing subtracted, False when it waits: config
    masters_admit.V_OTHER_STATE (or ``value``); an unknown value REFUSES."""
    if value is None:
        from exopipe.phase3.config import CFG
        value = CFG.masters_admit.V_OTHER_STATE
    if value not in POLICIES:
        raise Refusal(f'{GATE}: masters_admit.V_OTHER_STATE = {value!r} is not one of {POLICIES}')
    return value == NONE


def bare(cards, name):
    """True for a V residual (its header ``cards``) from which nothing was subtracted: card VCOADD = 'none'. No card: a co-add was.
    Another value REFUSES."""
    v = cards.get(VCOADD)
    if v is not None and v != NONE:
        raise Refusal(f'{GATE}: {name}: card {VCOADD} = {v!r} is not {NONE!r}')
    return v is not None


def bare_file(path):
    """bare() of the FITS image ``path``; a header that cannot be read REFUSES."""
    from astropy.io import fits
    try:
        return bare(fits.getheader(path, memmap=False), path)
    except (OSError, fits.VerifyError) as e:
        raise Refusal(f'{GATE}: {path}: its header cannot be read ({e}), so what was subtracted from it is not known')


def text(state):
    """'X-Y curve a, leakage tables b, leakage map c'."""
    return f'X-Y curve {state.curve}, leakage tables {state.tables}, leakage map {state.leakage}'


# ---- a night whose 10-minute Stokes V waits ---------------------------------------------------------------------------
# One file beside the night's window stacks says so to every later step, and to whoever cleans the tree: without the 10-second
# cubes, the stacks it lists are all the later run has. The whole night waits (every subband and band), or none of it.
NOTE = 'V_WAITING.json'
RELEASED = 'released'               # the co-adds of the night's calibration are installed: its Stokes V is made and searched


def note_path(root, lst, night):
    """<sub-LST root>/<LST>/<LST>_<night>/V_WAITING.json."""
    return os.path.join(root, lst, f'{lst}_{night}', NOTE)


def read_note(root, lst, night):
    """The note of one night, or None. One that cannot be read, or of another night, REFUSES."""
    p = note_path(root, lst, night)
    try:
        with open(p) as f:
            d = json.load(f)
        if (d['lst'], d['night']) != (lst, night) or d['state'] not in (WAITING, RELEASED):
            raise ValueError(f'it is of {d["lst"]} {d["night"]}, state {d["state"]!r}')
        return d
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refusal(f'{GATE}: {p}: cannot be read ({type(e).__name__}: {e}), so whether the night\'s Stokes V waits is not known')


def night_state(root, lst, night):
    """'waiting', 'released', or None: a night whose Stokes V never waited."""
    return (read_note(root, lst, night) or {}).get('state')


def noted_nights(root, lst, waiting_only=True):
    """{night} of the LST whose 10-minute Stokes V waits; ``waiting_only`` False: also those whose Stokes V waited."""
    nights = [os.path.basename(os.path.dirname(p)).split('_', 1)[1] for p in glob.glob(note_path(root, lst, '*'))]
    return {n for n in nights if night_state(root, lst, n) == WAITING or not waiting_only}


def write_note(root, lst, night, state, run_id, reasons=None, keep=None):
    """Write the night's note: ``state``, the ``reasons`` {subband or cell: text} and the stack folders to ``keep``."""
    from exopipe.phase3.core.record import atomic_write_json, utcnow
    old = read_note(root, lst, night) or {}
    if state == old.get('state') and (reasons is None or reasons == old.get('reasons')):
        return
    atomic_write_json(note_path(root, lst, night), dict(
        code=CODE, lst=lst, night=night, state=state, reasons=reasons if reasons is not None else old.get('reasons'),
        keep=keep or old.get('keep'), note='KEEP the stacks listed: the later Stokes V search of the night is made from them',
        history=(old.get('history') or []) + [dict(utc=utcnow(), state=state, run_id=run_id)]))


def is_waiting(v_products):
    """True for an admissions.csv v_products entry of a night whose Stokes V waits."""
    return str(v_products or '').startswith(f'{WAITING} ({CODE}: ')


def is_bare(v_products):
    """True for an admissions.csv v_products entry of a night whose Stokes V was taken with nothing subtracted."""
    return str(v_products or '').startswith(BARE + ' (')


def is_admitted(v_products):
    """True for an admissions.csv v_products entry of a night with V products: a co-add subtracted, or nothing."""
    return v_products == 'admitted' or is_bare(v_products)


def bare_reason(lst, band, date, night, coadd, what):
    """Why nothing is subtracted from the Stokes V of one night: the same words in every record."""
    return (f'LST {lst}, {band}, {date}: Stokes V is searched with nothing subtracted: the night has {text(night)}, {what} has '
            f'{text(coadd)}')


def reason(lst, band, date, night, coadd, what):
    """Why the Stokes V search of one night waits: the unit's reason, the same words in every record."""
    return (f'{CODE}: LST {lst}, {band}, {date}: Stokes V waits for a co-add of its own calibration: the night has {text(night)}, '
            f'{what} has {text(coadd)}')
