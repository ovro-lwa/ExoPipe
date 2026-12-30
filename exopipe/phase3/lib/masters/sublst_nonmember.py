"""exopipe3 frames --tier sublst --stages nonmember - the 10-minute (sub-LST) residual of ONE night that is NOT in the
window Masters (the per-hour arm A; the batch arm A is `masters --tier sublst --stages loo`).

Ruling: Gregg 2026-11-12 - nights that are not in a Master are searched as non-members against the frozen Masters
("Approved."). The arithmetic is production's for a night of weight 0 (clv15/phase3_sublst_loo.py since clv15 5b1fc5b,
Gregg 2026-11-11: a listed night without a co-add weight "is subtracted against the Master of the weighted nights"), with
the Master READ FROM ITS INSTALLED FILE instead of being recomputed from every night's stack.

Words used here. Window stack: the image of one of the six 10-minute sidereal windows of an LST hour on one night (the
weighted mean of its 10-s frames with the deep flux scale baked in, Jy/beam; written by the stack stage). Window Master:
the night-weighted mean of one window over its member nights (Jy/beam; weight = the night's weight in the frozen deep
co-add record; written as float32 by the batch stage). Member (constituent): a night with a weight above 0 in the Master's
weights record. Non-member: any other night - one the record lists with weight 0 (rejected by the deep co-add, or listed
as a non-member when the Master was built) or one the record does not hold at all (a night newer than the Master).

Unit of work: one (LST hour, night, subband), Stokes I and V: unit nonmember_<LST>_<night>_<sb>, one per subband of the
night's job plan (the admission of the stack stage decides which subbands a night owes; this stage changes none of it).
Per window k and Stokes S of the night:
    residual = window stack - installed window Master         (float64 difference of the two float32 images, stored float32)
    NaN where the stack or the Master has no data. No other night's stack is read; no leave-one-out is needed, because the
    night is not in the Master. The Jupiter mask of the Masters (per member night, applied when the Master was built) is in
    the installed pixels already; the night's own residual keeps Jupiter, as in production.
Stokes V of a night whose V stacks have another calibration state than an installed V window Master (core/v_state.py): with
masters_admit.V_OTHER_STATE 'none' (Gregg 2026-12-30) NOTHING is subtracted from the night's Stokes V, in every window and
subband alike: residual = window stack, with VCOADD 'none', SUBTRACT 'none', LOOMSTR 'none', LOONCOAD 0, JUPMASK 0 (v_plan);
with 'wait' its Stokes V waits (V_WAITING.json) for window Masters of its own state.

Inputs (read only; fingerprinted in the unit record):
  the night's job plan: the done admit record admit_<LST>_<night> of this run root (step frames or masters) and its plan
      files <out>/_plans/sublst_jobs_<LST>_<night>[_deepflow].txt;
  the night's stack: <root>/<LST>/<LST>_<night>/<sb>/<S>/sublst_<LST>_<night>_<sb>_<S>_w<k>.fits with its _nframes and _pb
      siblings and admission_<LST>_<night>_<sb>_<S>.csv, and the evidence that the stack jobs completed
      (masters_sublst.NONMEMBER_STACK_EVIDENCE: 'record' = the done stack record stack_<LST>_<night>_<sb> of this run root;
      'log' = the stacker's own completion line in <root>/<LST>/logs/<LST>_<night>_<sb>_<S>.log, for parity runs on
      production stacks, which have no record);
  the installed window Masters: <root>/<LST>_masters/<sb>/<S>/sublst_master_<LST>_<sb>_<S>_w<k>.fits + _weights.csv
      (night, weight);
  data_decisions.csv through core.exclusions and the co-add's own reader (the two readers the stack stage uses).
Outputs (production's names; the header is the stack's own header - its own time block - plus production's residual
cards, in production's order: SUBTRACT, LOONCOAD = the Master's weighted nights, LOOMSTR, CODE, JUPMASK = the Master's
card, LSTBIN, DURATION; no BINMSTR):
  <root>/<LST>/<LST>_<night>/<sb>/<S>/sublst_<LST>_<night>_<sb>_<S>_w<k>_resid_loo.fits   [sublst_nonmember_residual]
  run records <out>/_records/<caller's step>/nonmember_<LST>_<night>_<sb>.json
No PRODNAME: this residual (set A, the arm-A tree) is an intermediate, not a product. It is not archived; the wideband stage
averages it, and the search and the archive read the x2 residual of the same window (set B, lib/flow/sublst_nonmember_refine.py),
which carries the window's name (window_residual_name). A name here would give two files one name.
The non-member mark: production's residual carries no card of its own for it. The mark is the stack's NONMEMB card
(written by the stacker, inherited here through the header copy) and, for this stage's products, the product class and
the Master's weights record, which does not weight the night. No card is invented here.

Failure modes (exit 2 = refused, the gate named in the record; nothing is written by a refused unit):
  N-1  the night is excluded for the subband in data_decisions.csv, or Phase 2 refused the subband, or the two exclusion
       readers disagree (G-M01).
  N-2  no done admit record of the night under this run root (the stack stage has not run), or its plan files changed.
  N-3  a stack job of the night's plan is not complete by the evidence (G-S05: record not done, or no completion line).
  N-4  the night's stack is incomplete on disk: no admission record, the admission record and the window files disagree
       (a window missing or extra, NFRAMES), no window at all, a sibling (_nframes, _pb) missing, or the windows on disk
       are not those of the stack record / completion line.
  N-5  the night IS a member (weight above 0 in an installed window Master): its residual needs the leave-one-out path
       of the batch stage `masters --tier sublst --stages loo` (unit loo_<LST>_<sb>). Checked first (master_member), before
       the stack evidence: the unit ends NO-INPUT (exit 3; Gregg 2026-11-13: a member night's 10-minute products stay the
       batch chain's, the per-hour chain goes on), its record names the member windows (meta master_member).
  N-6  no installed window Master of the (LST, subband, Stokes) at all: `masters --tier sublst --stages loo` writes them.
  N-7  the installed Master of ONE window is missing where the night has a stack: that window's residual is an item
       refusal (production's batch writes no residual for a window without a Master either); the unit completes with
       the other windows. When NO window of the night has a Master the unit is refused as a whole, before anything is
       moved or written.
  N-8  an installed Master cannot be subtracted: no weights record; its header disagrees with its weights record by the
       Master's own content test (tests_sublst.master_record_problems: COADDOP of another generation, LSTWIN, NCOADD,
       CONSTDIG, the HISTORY lists of constituents and of nights not in the Master, fewer than
       masters_sublst.LOO_MIN_WEIGHTED_NIGHTS weighted nights, no JUPMASK card); another image shape; or a constituent
       excluded in data_decisions.csv now (the Master must be rebuilt by the batch stage).
  N-9  the stack and the Master carry different flux scales (baked flag, pixel factor): production refuses such a window;
       or the stack's pixels do not carry the flux correction (FLUXBAKE is not True).
  N-10 the stack's own time block (DATE-OBS, DATE-END) cannot be read: no DURATION is assumed.
  N-11 residuals of an earlier run where this unit writes, without --fresh --supersede TAG (G-S01). A rerun of the
       per-hour chain's own step keeps a unit the hour's own run finished (tier_sublst.perhour_stand).
  N-12 a written residual fails its content test (class sublst_nonmember_residual: the pixel identity, exact; never
       waivable): every residual the unit wrote is removed and the unit is refused.
With --fresh --supersede TAG the earlier residuals are moved to <out>/_superseded/<TAG>/ (sha1 manifest) once every gate
N-1 to N-10 has passed; a unit that then fails while writing, or at N-12, leaves no residual of its own and the earlier
ones under _superseded/<TAG>/ (as every stage with --supersede).
Exit 3 (no input, never done): the plan holds no job of the night in this selection (the admission left every subband
out by rule; the reasons are in the admit record). Exit 1: an error (for example an unreadable FITS file).

Per-hour interface (frames --tier sublst imports this, as it imports tier_sublst.stack_night):
  nonmember_night(run, lst, night, sublst_root=None, subbands=None, stokes=('I', 'V'), workers=None, fresh=False,
                  supersede=None, resume=False, stack_planned=False) -> {'units', 'would_refuse'}
"""
import csv
import glob
import os
import re

from exopipe.common import xy_curve
from exopipe.phase3.core import record
from exopipe.phase3.core import v_state as VS
from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.masters import tier_sublst as TS

STAGE = 'nonmember'
PRODUCT_CLASS = 'sublst_nonmember_residual'
OTHER_CURVE = 'N-14 other X-Y calibration'       # gate of a Stokes V window that is not subtracted (common/xy_curve.py)
BATCH_STAGE = 'masters --tier sublst --stages loo'      # writes the window Masters and the member (leave-one-out) residuals
STACK_STAGE = 'frames --tier sublst --stages stack'     # writes a night's window stacks (admit + stack)
STACK_EVIDENCE = ('record', 'log')
CODE_COMMENT = 'exopipe3 lib/masters/sublst_nonmember.py'
# Gregg 2026-11-13 (R-GREGG-20261113-PERHOUR-CHAIN-SNAPSHOT-CUBE-BEFORE-TENMIN-MEMBER-NIGHTS-NO-INPUT): a night that is IN
# the window Masters ends the per-hour 10-minute steps no-input, its 10-minute products stay the batch chain's; membership
# is per subband (master_member)
MEMBER_NO_INPUT = ("its 10-minute products are the batch chain 'sublst-lst''s, so the per-hour 10-minute steps end no-input "
                   "(Gregg 2026-11-13)")


# =====================================================================================================================
# names
# =====================================================================================================================

V_PART = '_V'       # ends the name of the unit of a night's Stokes V alone: it waits, or came after its Stokes I (v_night)


def unit_name(lst, night, sb):
    return f'nonmember_{lst}_{night}_{sb}'


def master_products(root, lst, sb, S, k):
    """(window Master, its weights record) of window k under the installed <root>/<LST>_masters/ (the batch stage's names,
    clv15/phase3_sublst_loo.py:153-156)."""
    base = os.path.join(root, f'{lst}_masters', sb, S, f'sublst_master_{lst}_{sb}_{S}_w{k}')
    return base + '.fits', base + '_weights.csv'


_WEIGHTS = {}          # weights record path -> ((size, mtime_ns), {night: weight}): each record parsed once while unchanged


def _weights_of(wp):
    """{night: weight} of a window Master's weights record, parsed once per process while its size and mtime stand. An
    unreadable record refuses, naming the file (it may be being rewritten by the batch stage `loo`)."""
    try:
        st = os.stat(wp)
        key = (st.st_size, st.st_mtime_ns)
        hit = _WEIGHTS.get(wp)
        if hit is None or hit[0] != key:
            hit = _WEIGHTS[wp] = (key, dict(read_weights(wp)))
        return hit[1]
    except (OSError, ValueError, KeyError) as e:
        raise Refusal(f'N-5: the weights record {wp} of an installed window Master cannot be read ({type(e).__name__}: '
                      f'{e}): membership of the night cannot be decided') from None


def master_member(root, lst, sb, night):
    """[(Stokes, window, weight)] of the installed window Masters of (LST, subband) under <root>/<LST>_masters/ whose weights
    record gives the night a weight above 0: the night IS in the Master there (N-5). Membership is per subband, both
    Stokes: the batch unit loo_<LST>_<sb> writes both. As in assess, only a Master whose FITS is installed counts; a Master
    without its weights record is not read here (N-8 judges it). An unreadable weights record refuses (_weights_of)."""
    out = []
    pat = os.path.join(root, f'{lst}_masters', sb, '[IV]', f'sublst_master_{lst}_{sb}_[IV]_w[0-9]_weights.csv')
    for wp in sorted(glob.glob(pat)):
        q = re.search(rf'_{re.escape(sb)}_([IV])_w(\d)_weights\.csv$', wp)
        if not q or not os.path.isfile(wp[:-len('_weights.csv')] + '.fits'):
            continue
        w = _weights_of(wp).get(night)
        if w is not None and w > 0:
            out.append((q.group(1), int(q.group(2)), w))
    return out


def member_unless_excluded(root, lst, sb, night):
    """master_member of a subband night that is not excluded; [] for an excluded one, whose own refusal (N-1 / T-1 / the
    stack's) comes first. Excluded = the 10-minute tier's own reader (core.exclusions.admission('sublst')), as the tree and
    wideband stages read it; the two-readers check G-M01 stays with the stages that run it. The one entry of every
    per-hour 10-minute stage (Gregg 2026-11-13). An unreadable weights record raises Refusal (_weights_of)."""
    from exopipe.phase3.core import exclusions
    if exclusions.admission('sublst').is_excluded(lst, sb, night):
        return []
    return master_member(root, lst, sb, night)


def all_member(root, lst, night, subbands):
    """{subband: member} when the night IS in the window Masters of EVERY given subband (none excluded), else None: the
    stack stage then writes no job plan of the night, and the stages after it end no-input instead of refusing N-2."""
    m = {sb: member_unless_excluded(root, lst, sb, night) for sb in subbands}
    return m if subbands and all(m.values()) else None


def member_stack_unit_name(lst, night, sb):
    """The no-input unit of a member subband at the per-hour stack stage. NOT stack_unit_name: that record would shadow
    the batch stack's done record of the same night (tier_sublst.stack_record takes the newest across steps)."""
    return f'stack-member_{lst}_{night}_{sb}'


def member_why(lst, night, sb, member):
    """The no-input reason of a per-hour 10-minute unit of a member subband."""
    return (f'{lst} {night} {sb}: the night IS in the installed window Master(s) ('
            + ', '.join(f'w{k} Stokes {S} weight {w:g}' for S, k, w in member[:12]) + f'): {MEMBER_NO_INPUT}')


def band_member(root, lst, band, night):
    """{subband: master_member} of the band's member subbands (a subband is its own member) where the night IS in the
    installed window Masters. A wideband group with ANY member subband is a member: its windows stack that subband's
    batch residuals, so its 10-minute products are the batch chain's too."""
    from exopipe.phase3.core import cells
    return {sb: m for sb in cells.band_members(band) for m in [member_unless_excluded(root, lst, sb, night)] if m}


def band_member_why(lst, night, band, bm):
    """The no-input reason of a per-hour 10-minute unit of a member band (band_member's dict)."""
    if list(bm) == [band]:
        return member_why(lst, night, band, bm[band])
    return (f'{lst} {night} {band}: the night IS in the installed window Masters of {len(bm)} member subband(s) '
            f'({", ".join(sorted(bm, key=lambda s: int(s[:-3])))}): {MEMBER_NO_INPUT}')


def residual_path(window):
    """The arm-A residual of a window stack: the stack's name with _resid_loo (clv15/phase3_sublst_loo.py:185)."""
    return window[:-5] + '_resid_loo.fits'


def stack_evidence_kind():
    how = TS._sec().NONMEMBER_STACK_EVIDENCE
    if how not in STACK_EVIDENCE:
        raise Refusal(f'masters_sublst.NONMEMBER_STACK_EVIDENCE must be one of {STACK_EVIDENCE}, not {how!r}')
    return how


# =====================================================================================================================
# the arithmetic and the header (production's lines for a night of weight 0)
# =====================================================================================================================

def subtract(stack, master):
    """residual (float32) = stack - Master, formed in float64 from the two images as stored; NaN where either has no data.
    clv15/phase3_sublst_loo.py:165-168 for a night of weight 0: there the leave-one-out mean IS the window mean (the night
    added nothing to the sum or the weight) and the residual is NaN where the night or the mean has no data. The one
    difference: production subtracts the mean before it is rounded to float32 for the Master file; here the Master is the
    installed float32 file."""
    import numpy as np
    d = np.asarray(stack, dtype=np.float64)
    m = np.asarray(master, dtype=np.float64)
    if d.shape != m.shape:
        raise Refusal(f'N-8: window stack shape {d.shape} != window Master shape {m.shape}')
    return np.where(np.isfinite(d) & np.isfinite(m), d - m, np.nan).astype(np.float32)


def duration_s(header):
    """DURATION of a window (s): its last frame's end minus its first frame's start, from the stack's own time block
    (DATE-END - DATE-OBS, rounded to 0.1 s; clv15/phase3_sublst_loo.py:180). An unreadable time block refuses (N-10):
    production falls back to TEFFSEC or 600 s there; an epoch product carries its own time, so nothing is assumed here."""
    try:
        from astropy.time import Time
        return round((Time(header['DATE-END']) - Time(header['DATE-OBS'])).sec, 1)
    except Exception as e:
        raise Refusal(f'N-10: the stack\'s own time block (DATE-OBS, DATE-END) cannot be read ({type(e).__name__}: {e}) - '
                      f'no DURATION is assumed')


# THE NAME OF A 10-MINUTE WINDOW RESIDUAL, in the archive writer's form (exopipe_ops tenmin_archive_release1.py:140-141 PROC['resid'],
# :382-393 make_name): <scope>_<S>_10min_Taper_Robust+0.0_shflux_dewarped_aligned_msub_LST<hh>_bin<k>_<epoch>.fits, the epoch the
# window's first frame start (a subband: the residual's own DATE-OBS, the stack's; a wideband: the earliest DATE-OBS of its member
# window stacks, :770-778). Stamped as PRODNAME on the x2 residual (set B) only, the file the search reads and the archive names:
# R-GREGG-20261113-SPEEDUP-CHECKIN-TEN-ANSWERS (9b); the file keeps its production name until the next full rebuild.
RESIDUAL_NAME_FORM = dict(cadence='10min', taper='Taper', robust=0.0, proc=('shflux', 'dewarped', 'aligned', 'msub'))
PRODNAME_COMMENT = 'Phase 3 product name (grammar; CONTINUE cards)'


def window_residual_name(scope, stokes, lst, k, epoch):
    """products.build_name of the residual of window ``k`` of ``lst`` (scope a subband or a wideband group, epoch the ISO time of
    the window's first frame start), checked to round-trip through products.parse_name; ValueError when it cannot be built or
    does not round-trip (the caller refuses: no residual carries a name that is not its own)."""
    from exopipe.phase3.core import products
    f = RESIDUAL_NAME_FORM
    name = products.build_name(scope=scope, stokes=stokes, cadence=f['cadence'], taper=f['taper'], robust=f['robust'],
                               proc=list(f['proc']), lst=lst, lst_bin=int(k), epoch=str(epoch).strip())
    p = products.parse_name(name)
    if p.get('grammar') != 'phase3' or products.build_name(**p) != name:
        raise ValueError(f'the window residual name {name} does not round-trip through products.parse_name')
    return name


def wideband_window_epoch(stack_dir, lst, night, members, S, k):
    """The epoch of a wideband window's name: the earliest DATE-OBS (by MJD) of its members' window stacks
    <stack_dir>/<lst>_<night>/<sb>/<S>/sublst_<lst>_<night>_<sb>_<S>_w<k>.fits (stack_dir = <sublst root>/<lst>;
    tenmin_archive_release1.py:774-776). Headers read without a memory map. OSError / KeyError / ValueError when a member stack
    or its DATE-OBS cannot be read."""
    from astropy.io import fits
    from astropy.time import Time
    if not members:
        raise ValueError('no member subbands')
    t = []
    for sb in members:
        mp = os.path.join(stack_dir, f'{lst}_{night}', sb, S, f'sublst_{lst}_{night}_{sb}_{S}_w{int(k)}.fits')
        t.append(str(fits.getheader(mp, memmap=False)['DATE-OBS']).strip())
    return min(t, key=lambda x: Time(x, format='isot', scale='utc').mjd)


def bare_cards(rh):
    """The cards of a Stokes V window residual from which nothing was subtracted (core/v_state.py), arm A and x2 alike."""
    rh[VS.VCOADD] = VS.BARE_CARD
    rh['SUBTRACT'] = (VS.NONE, 'nothing subtracted from this Stokes V window')
    rh['LOONCOAD'] = (0, 'nights in the subtracted Master (none)')
    rh['LOOMSTR'] = (VS.NONE, 'no window Master subtracted')
    rh['JUPMASK'] = (0.0, 'arcmin, no Master subtracted: no mask')


def bare_card_problems(h):
    """What is wrong in the cards of a residual that says VCOADD 'none' (bare_cards), []."""
    want = {'SUBTRACT': VS.NONE, 'LOONCOAD': 0, 'LOOMSTR': VS.NONE, 'JUPMASK': 0.0}
    return [f'VCOADD none, but {k} {h.get(k)!r} (not {v!r})' for k, v in want.items() if h.get(k) != v]


def residual_header(stack_header, master_header, master_path, k, n_weighted, code):
    """The residual's header: the stack's own header (its own time block) plus the cards of clv15/phase3_sublst_loo.py
    :169-184, same keywords, values, comments and order. n_weighted = the Master's weighted nights (LOONCOAD: the nights in
    the Master this night was subtracted against; for a non-member none is left out). code = this code's commit (CODE).
    master_header None: a Stokes V window from which nothing was subtracted (bare_cards)."""
    rh = stack_header.copy()
    if master_header is None:
        bare_cards(rh)
        rh['CODE'] = (str(code)[:68], CODE_COMMENT)
    else:
        rh['SUBTRACT'] = ('leave-one-out window Master', 'sub-LST arm A1: cube-data Master, this night left out')
        rh['LOONCOAD'] = (int(n_weighted), 'nights in the leave-one-out Master')
        rh['LOOMSTR'] = (os.path.basename(master_path)[:68], 'central window Master (all nights)')
        rh['CODE'] = (str(code)[:68], CODE_COMMENT)
        rh['JUPMASK'] = (master_header['JUPMASK'], 'arcmin, Jupiter masked per night in the leave-one-out Master')
    # cards the 10-minute search reads: LSTBIN selects the window PB and names the product; BINMSTR must not be present
    rh['LSTBIN'] = (int(k), 'sidereal window index (sub-LST)')
    rh['DURATION'] = (duration_s(rh), 's, first frame start to last frame end')
    if 'BINMSTR' in rh:
        del rh['BINMSTR']
    return rh


def write_residual(item, code):
    """Read the night's window stack and the installed window Master of one item of assess(), write the residual."""
    import numpy as np
    from astropy.io import fits
    from exopipe.phase3.core import fitsio
    with fits.open(item['stack'], memmap=False) as h:
        d = np.asarray(h[0].data, dtype=np.float64)
        hh = h[0].header.copy()
    if item['bare']:                              # nothing is subtracted: the Master is not opened
        m, mh = np.zeros_like(d), None
    else:
        with fits.open(item['master'], memmap=False) as h:
            m = np.asarray(h[0].data, dtype=np.float64)
            mh = h[0].header.copy()
    r = subtract(d, m)
    rh = residual_header(hh, mh, item['master'], item['k'], item['n_weighted'], code)
    return fitsio.write_fits(item['resid'], r, rh, overwrite=False)


# =====================================================================================================================
# the night's plan and stack (the stack stage's admission and completion; nothing of it is changed here)
# =====================================================================================================================

def night_plan(run, opts, lst, night, planned_now=False):
    """(jobs [(cell, subband, [Stokes], cube root)], plan files, how) of ONE night: the plan of its admit record
    admit_<LST>_<night>, read with tier_sublst.load_plan (sha1 of the plan files checked). The admit record is under the
    step that stacked the night - frames (per hour, stack_night) or masters (--cells <LST>_<night> --stages admit,stack);
    the newest wins, as tier_sublst.stack_record does for the stack records."""
    key = f'{lst}_{night}'
    best = None
    for step in dict.fromkeys((run.step,) + TS.STACK_RECORD_STEPS):
        rec = record.load_record(run.out_root, step, f'admit_{key}')
        if rec is not None and (best is None or str(rec.get('finished', '')) > str(best[1].get('finished', ''))):
            best = (step, rec)
    try:
        return TS.load_plan(run, opts, lst, key, planned_now, step=best[0] if best else None)
    except Refusal as e:
        raise Refusal(f'N-2: no job plan of the night {key}: {e} (the night\'s stack comes first: `{STACK_STAGE} --epochs '
                      f'{key}`)')


def night_owed(run, opts, lst, night):
    """{subband: [Stokes]} of the stack jobs of ONE night in its job plan (night_plan): the subbands, and their Stokes,
    that owe the night an arm-A residual. Empty when the plan holds no job of the night (a job of another night's cell
    does not count). Raises Refusal (N-2) when this root holds no usable plan of the night. The ONE reading of "the
    subbands of the night's plan" for the stages after this one (the wideband stage's arm-A gate, the tree entry's
    choice of bands). A night whose Stokes V waits (v_night) owes none for it."""
    jobs, _files, _how = night_plan(run, opts, lst, night)
    cell = f'{lst}_{night}'
    owed = {}
    for c, sb, st, _cr in jobs or []:
        if c == cell:
            owed.setdefault(sb, [])
            owed[sb] += [S for S in st if S not in owed[sb]]
    if owed and VS.night_state(run.out_root, lst, night) == VS.WAITING:
        owed = {sb: [S for S in st if S != 'V'] for sb, st in owed.items()}
    return owed


def v_made_bare(root, lst, night, subbands):
    """How the night's arm-A V residuals on disk in ``subbands`` were made: True nothing subtracted (card VCOADD), False a window
    Master subtracted, None no such residual. Both kinds REFUSE: one night is made one way."""
    cell = f'{lst}_{night}'
    ways = {VS.bare_file(p) for sb in subbands for p in _earlier(root, lst, cell, sb, ['V'])}
    if len(ways) > 1:
        raise Refusal(f'{VS.GATE}: {cell}: nothing was subtracted from some of its V residuals on disk, a window Master from '
                      f'others: one night is made one way (--fresh --supersede TAG makes them again)')
    return ways.pop() if ways else None


def v_night(root, lst, night, jobs):
    """(state, {subband or one-hour cell: why it waits}) of v_plan."""
    return v_plan(root, lst, night, jobs)[:2]


def v_plan(root, lst, night, jobs, redo=False):
    """(state, {subband or one-hour cell: why it waits}, why nothing is subtracted or None): what the night's 10-minute Stokes V
    does when its calibration is not that of the installed window Masters (core/v_state.py). ONE answer for the night, since a band
    averages several subbands and the deep-omission rule asks the one-hour search of the same night. When the V stacks of any subband
    have another state than the installed window Masters, nothing is subtracted from any V window of the night
    (masters_admit.V_OTHER_STATE 'none'), or the night's V waits for Masters of its state ('wait'). It waits under either while the
    one-hour Stokes V of any cell of the LST waits. State: 'waiting'; 'released' for a night that waited and no longer does; None
    for a night that never waited. A night with V residuals on disk keeps their way (their VCOADD card) unless ``redo`` (--fresh
    --supersede: they are moved aside). A state that cannot be read, or stacks of another calibration than the night's one-hour V
    image, REFUSE."""
    from exopipe.phase3.lib.masters import admit as A, admit_stages as AS
    cell = f'{lst}_{night}'
    owed = sorted({sb for c, sb, st, _cr in jobs or [] if c == cell and 'V' in st})
    old = VS.night_state(root, lst, night)
    if not owed:
        return old, {}, None
    made = any(_earlier(root, lst, cell, sb, ['V']) for sb in owed)
    if made and not (redo and VS.takes_none()):                              # its V residuals are made
        return old and VS.RELEASED, {}, ('nothing was subtracted from the V residuals of the night already made'
                                         if v_made_bare(root, lst, night, owed) else None)
    why, hour, other = {}, {}, {}
    for p in sorted(glob.glob(os.path.join(TS.cfg().paths.COADD_SB_ROOT, f'{lst}_*', 'coadd_final', A.ADMISSIONS))):
        cd = os.path.dirname(os.path.dirname(p))
        hour.update({os.path.basename(cd): r['v_image'] for r in A._rows(p) if r.get('date') == night and r.get('v_image')})
        row = AS.v_waiting(cd).get(night)
        if row:
            why[os.path.basename(cd)] = row['v_products']
    for sb in owed:
        stacks = {w: VS.of_file(w) for w in sorted(glob.glob(os.path.join(TS.stack_products(root, lst, cell, sb, 'V')['dir'],
                                                                          f'sublst_{cell}_{sb}_V_w[0-9].fits')))}
        if not stacks:
            continue
        mine = VS.of_all(stacks, f'the 10-minute V stacks of {cell} {sb}')
        for w in stacks:
            mp, _wp = master_products(root, lst, sb, 'V', int(w[:-5].rsplit('_w', 1)[1]))
            if os.path.isfile(mp) and VS.of_file(mp) != mine:                # no Master: N-6 / N-7 decide
                other[sb] = (mine, VS.of_file(mp), 'the window Master ' + mp)
        img = hour.get(f'{lst}_{sb}')
        if img and os.path.isfile(img):
            b = VS.of_file(img)
            if mine[:2] != b[:2]:                   # (the leakage map may be taken out of the one-hour images only)
                raise Refusal(f'{VS.GATE}: {cell} {sb}: the 10-minute V stacks have {VS.text(mine)}, the one-hour V image {img} '
                              f'has {VS.text(b)}: one night has one calibration')
    bare = None
    if other and VS.takes_none():
        sb, x = sorted(other.items())[0]
        bare = f'{VS.bare_reason(lst, sb, night, *x)}; subbands of another state: {", ".join(sorted(other))}'
    else:
        why.update({sb: VS.reason(lst, sb, night, *x) for sb, x in other.items()})
    if made:                                                                 # made again: not held by the one-hour V
        return old and VS.RELEASED, {}, bare
    return (VS.WAITING if why else old and VS.RELEASED), why, bare


def _completion(log, cell, sb, S):
    """The stacker's last completion line 'SUBLST <cell> <sb> <S> ... windows=<n>' in its log (production's own evidence
    of a complete stack job, sublst_stack_pass.sh:23), or None."""
    try:
        with open(log, errors='replace') as f:
            done = [l.strip() for l in f if re.match(rf'^SUBLST {re.escape(cell)} {re.escape(sb)} {S} ', l)]
    except OSError:
        return None
    return done[-1] if done else None


def stack_state(run, root, lst, cell, sb, stokes, how):
    """What the night's stack of one subband holds, and whether it is complete.
    Returns (problems [str], windows {Stokes: [(k, window path)]}, inputs [path], notes [str]). problems is empty only
    when, for every Stokes the plan owes (a Stokes whose stack job was refused and is admitted as refused by
    masters_sublst.LOO_ADMITS_REFUSED_STACKS is not owed, as in the batch stage):
      - the stack job completed by the evidence ``how`` ('record': tier_sublst.stack_gate, G-S05; 'log': the stacker's
        completion line), and
      - the admission record agrees with the window files (content test admission_matches_windows of class
        sublst_admission: per window the used frames = NFRAMES, a window file exactly where frames were used), at least
        one window exists, every window has its _nframes and _pb siblings, and the windows on disk are those the
        evidence names (the record's sublst_window outputs; the completion line's windows= count)."""
    from exopipe.phase3.lib.masters import tests_sublst as TST
    night = cell.split('_', 1)[1]
    problems, windows, inputs, notes = [], {}, [], []
    owed = list(stokes)
    rec = None
    if how == 'record':
        bad, refused = TS.stack_gate(run, lst, sb, [(cell, sb, list(stokes), None)])
        if bad:
            problems.append(f'N-3 (G-S05): stack job(s) not complete by their record: {bad}')
        if refused and not bad:
            notes.append(f'stack jobs refused and admitted as refused (LOO_ADMITS_REFUSED_STACKS): {refused} - no residual '
                         f'owed for them')
        owed = [S for S in stokes if (cell, S) not in refused]
        rec = TS.stack_record(run, lst, night, sb)
    for S in owed:
        P = TS.stack_products(root, lst, cell, sb, S)
        wins = sorted(glob.glob(os.path.join(P['dir'], f'sublst_{cell}_{sb}_{S}_w[0-9].fits')))
        windows[S] = [(int(w[:-5].rsplit('_w', 1)[1]), w) for w in wins]
        inputs += [P['admission']] + wins
        if how == 'log':
            line = _completion(P['log'], cell, sb, S)
            inputs.append(P['log'])
            if line is None:
                problems.append(f'N-3: no completion line "SUBLST {cell} {sb} {S} ..." in {P["log"]}')
            else:
                m = re.search(r'windows=(\d+)', line)
                if not m or int(m.group(1)) != len(wins):
                    problems.append(f'N-4: {len(wins)} window file(s) of Stokes {S} on disk, completion line: {line[:160]}')
        elif rec is not None and not problems:
            listed = sorted(o.get('path') for o in rec.get('outputs') or []
                            if o.get('class') == 'sublst_window' and os.path.dirname(str(o.get('path'))) == os.path.abspath(P['dir']))
            if listed != [os.path.abspath(w) for w in wins]:
                problems.append(f'N-4: the stack record lists {len(listed)} Stokes {S} window(s), {len(wins)} are on disk')
        if not os.path.isfile(P['admission']):
            problems.append(f'N-4: no admission record {P["admission"]}')
            continue
        try:
            ok, _value, detail = TST.admission_matches_windows(P['admission'])
        except Exception as e:                        # an unreadable admission record or window header: incomplete
            ok, detail = False, f'{type(e).__name__}: {e}'
        if not ok:
            problems.append(f'N-4: admission record and window files of Stokes {S} disagree: {str(detail)[:300]}')
        if not wins:
            problems.append(f'N-4: no window stack of Stokes {S} under {P["dir"]}')
        for w in wins:
            miss = [os.path.basename(w[:-5] + sfx) for sfx in ('_nframes.fits', '_pb.fits') if not os.path.isfile(w[:-5] + sfx)]
            if miss:
                problems.append(f'N-4: {os.path.basename(w)} lacks its sibling(s) {miss}')
    return problems, windows, inputs, notes


# =====================================================================================================================
# the installed window Masters
# =====================================================================================================================

def read_weights(path):
    """[(night, weight)] of a window Master's weights record (the batch stage's _weights.csv: columns night, weight -
    weight = the night's weight in the Master, 0 for a night that is listed and not a constituent)."""
    with open(path, newline='') as f:
        return [(r['night'], float(r['weight'])) for r in csv.DictReader(f)]


def master_problems(header, rows, k, ex, lst, sb):
    """Why an installed window Master cannot be subtracted (N-8), [] when it can: the Master's header against its own
    weights record, by the SAME function as the Master's content test (tests_sublst.master_record_problems: COADDOP,
    LSTWIN, NCOADD = the weighted nights, at least LOO_MIN_WEIGHTED_NIGHTS of them, CONSTDIG = md5 of the listed nights,
    HISTORY = the constituents and the nights not in the Master, a JUPMASK card), plus: at least PER_NIGHT_MIN weighted
    nights (the residual's LOONCOAD), and no constituent excluded now. The content test's comparison with the frozen deep
    record is the batch stage's: an installed Master stays the reference after the deep record has moved on."""
    from exopipe.phase3.lib.masters import tests_sublst as TST
    s = TS._sec()
    weighted = sorted(n for n, w in rows if w > 0)
    out = list(TST.master_record_problems(header, rows, k))
    if len(weighted) < int(s.PER_NIGHT_MIN):
        out.append(f'{len(weighted)} weighted night(s): fewer than the {s.PER_NIGHT_MIN} a residual needs (PER_NIGHT_MIN)')
    gone = [n for n in weighted if ex.is_excluded(lst, sb, n)]
    if gone:
        out.append(f'constituent night(s) {gone} are excluded in data_decisions.csv now (exclusion is absolute: the Master '
                   f'must be rebuilt)')
    return out


def flux_scale(header):
    """(baked flag, pixel factor rounded to 1e-6): the flux scale a 10-minute image carries (FLUXBAKE; SHSCALE x FLUXCORR),
    as clv15/phase3_sublst_loo.py:123 compares it between the stacks of one window. The window Master carries the cards
    of its first night's stack (loo:147-149), which production refused to differ from any other night's."""
    from exopipe.phase3.lib.masters import flux_correction as FC
    f = FC.pixel_factor(header)
    return (FC.pixels_carry_correction(header), None if f is None else round(f, 6))


# =====================================================================================================================
# assessment of one unit (read only: the plan of a dry run and the gates of a real run)
# =====================================================================================================================

def phase2_curve(lst, sb, night):
    """The X-Y calibration named by the night's one-hour Stokes V image of Phase 2; None without such an image, or one whose header
    cannot be read (the one-hour tier refuses its Stokes V: admit_stages.v_status)."""
    from exopipe.phase3.core import inputs as I
    sci = I.latest_science_dir(lst, night)
    p = I.stokes_v_image(sci, sb[:-3]) if sci else None
    try:
        return xy_curve.of_file(p) if p else None
    except OSError:
        return None


def assess(run, root, lst, cell, sb, stokes, how, ex, bare=False):
    """Everything one unit needs to know before it writes, without writing: {'refuse': the unit's refusal or None,
    'items': [{'S', 'k', 'stack', 'master', 'weights', 'resid', 'n_weighted', 'refuse', 'gate'}] one per window stack of the
    night (refuse/gate set for an item refusal, N-7), 'inputs': [path], 'notes': [str]}. ``ex``: the core Exclusions. ``bare``:
    nothing is subtracted from the night's Stokes V (v_plan): its Masters are neither judged nor inputs of the unit, only which
    windows have one (as Stokes I) and that the night is not a member of it."""
    from astropy.io import fits
    from exopipe.phase3.lib.masters import loo_link
    night = cell.split('_', 1)[1]
    out = {'refuse': None, 'items': [], 'inputs': [], 'notes': []}
    problems, windows, inputs, notes = stack_state(run, root, lst, cell, sb, stokes, how)
    out['inputs'] += inputs
    out['notes'] += notes
    if problems:
        out['refuse'] = (f'the stack of {cell} {sb} is missing or incomplete (evidence: {how}): ' + '; '.join(problems[:6])
                         + f' - run `{STACK_STAGE} --epochs {cell}` first (with --fresh --supersede TAG over earlier '
                           f'products); no residual is written from a partial stack')
        return out
    member, bad_master, bad_scale, bad_time, bad_curve, bad_state = [], [], [], [], [], []
    p2 = phase2_curve(lst, sb, night) if 'V' in windows else None
    for S in sorted(windows):
        mdir = os.path.join(root, f'{lst}_masters', sb, S)
        if not glob.glob(os.path.join(mdir, f'sublst_master_{lst}_{sb}_{S}_w[0-9].fits')):
            out['refuse'] = (f'N-6: no installed window Master of {lst} {sb} Stokes {S} under {mdir}: the batch stage '
                             f'`{BATCH_STAGE}` writes them (unit loo_{lst}_{sb}); a night is never subtracted without '
                             f'its installed Master')
            return out
        none = bare and S == 'V'
        for k, w in windows[S]:
            mp, wp = master_products(root, lst, sb, S, k)
            item = {'S': S, 'k': k, 'stack': w, 'master': mp, 'weights': wp, 'resid': residual_path(w), 'n_weighted': None,
                    'refuse': None, 'gate': None, 'bare': none}
            out['items'].append(item)
            if not os.path.isfile(mp):
                item['gate'] = 'N-7 no window Master'
                item['refuse'] = (f'N-7: no installed window Master {mp} for window {k} (the batch stage `{BATCH_STAGE}` '
                                  f'writes it; it writes none for a window with fewer than '
                                  f'{TS._sec().LOO_MIN_WEIGHTED_NIGHTS} weighted nights): no residual for this window')
                continue
            out['inputs'] += [] if none else [mp, wp]
            if not os.path.isfile(wp):
                bad_master.append(f'{os.path.basename(mp)}: no weights record {os.path.basename(wp)}')
                continue
            rows = read_weights(wp)
            mh = fits.getheader(mp, 0)
            wn = dict(rows).get(night)
            if wn is not None and wn > 0:
                member.append(f'w{k} Stokes {S} (weight {wn:g})')
                continue
            if wn is not None:
                out['notes'].append(f'w{k} Stokes {S}: the Master\'s record lists {night} with weight 0 (not a constituent)')
            bad = [] if none else master_problems(mh, rows, k, ex, lst, sb)
            sh = fits.getheader(w, 0)
            if not none and (sh.get('NAXIS1'), sh.get('NAXIS2')) != (mh.get('NAXIS1'), mh.get('NAXIS2')):
                bad.append(f'image {mh.get("NAXIS1")} x {mh.get("NAXIS2")} px, the stack {sh.get("NAXIS1")} x {sh.get("NAXIS2")}')
            if bad:
                bad_master.append(f'{os.path.basename(mp)}: ' + '; '.join(bad))
                continue
            if S == 'V':
                own, of_master = xy_curve.of(sh), xy_curve.of(mh)
                if p2 not in (None, own):
                    bad_curve.append(f'{os.path.basename(w)} {own!r}, the one-hour image {p2!r}')
                    continue
                if own != of_master and not none:
                    item['gate'] = OTHER_CURVE
                    item['refuse'] = (f'N-14: w{k} Stokes V was made with X-Y calibration {own!r}, the installed window Master with '
                                      f'{of_master!r} (their leakage of Stokes I differs): no residual until the window has a Master '
                                      f'of {own!r}')
                    continue
            try:
                fs = flux_scale(sh)
                fm = fs if none else flux_scale(mh)
            except RuntimeError as e:                         # FLUXBAKE without FLUXCORR (flux_correction.pixel_factor)
                bad_scale.append(f'w{k} Stokes {S}: {e}')
                continue
            mix = None if none else loo_link.scale_mix(mp, mh, [(w, sh)])       # the same number may belong to two versions
            if mix:
                bad_scale.append(f'w{k} Stokes {S}: {mix}')
                continue
            if fs != fm:
                bad_scale.append(f'w{k} Stokes {S}: stack (baked, pixel factor) {fs} != Master {fm}')
                continue
            if sh.get('FLUXBAKE') is not True:               # the residual inherits the card; its content test requires it
                bad_scale.append(f'w{k} Stokes {S}: the stack\'s pixels do not carry the flux correction (FLUXBAKE '
                                 f'{sh.get("FLUXBAKE")!r})')
                continue
            try:
                duration_s(sh)
            except Refusal as e:
                bad_time.append(f'{os.path.basename(w)}: {e}')
                continue
            if S == 'V' and not none:                         # one V calibration on both sides (another state: v_plan)
                try:
                    mine, theirs = VS.of_cards(sh, w), VS.of_cards(mh, mp)
                except Refusal as e:
                    bad_state.append(str(e))
                    continue
                if mine != theirs:
                    bad_state.append(VS.reason(lst, sb, night, mine, theirs, 'the window Master ' + mp))
                    continue
            item['n_weighted'] = 0 if none else sum(1 for _n, x in rows if x > 0)
    if member:
        out['refuse'] = (f'N-5: {cell} {sb}: the night IS a member of the installed window Master(s) - ' + ', '.join(member[:12])
                         + f': its residual needs the leave-one-out path (the Master without this night), which the batch '
                           f'stage `{BATCH_STAGE}` writes (unit loo_{lst}_{sb}); this stage serves only nights that are not '
                           f'in the Master (Gregg 2026-11-12)')
    elif bad_master:
        out['refuse'] = (f'N-8: installed window Master(s) of {lst} {sb} cannot be subtracted: ' + ' | '.join(bad_master[:4])
                         + f' - rebuild them with the batch stage `{BATCH_STAGE}`')
    elif bad_scale:
        out['refuse'] = (f'N-9: {cell} {sb}: the stack and the installed window Master carry different flux scales, or the '
                         f'stack\'s pixels do not carry the flux correction: '
                         + '; '.join(bad_scale[:4]) + ' (one flux scale per window, Gregg 2026-10-07; production refuses the '
                                                      'window, clv15/phase3_sublst_loo.py:123-125)')
    elif bad_curve:
        out['refuse'] = (f'N-14: {cell} {sb}: Stokes V stack(s) that do not name the X-Y calibration of the night\'s images: '
                         + '; '.join(bad_curve[:4]))
    elif bad_time:
        out['refuse'] = '; '.join(bad_time[:4])
    elif bad_state:
        out['refuse'] = f'{VS.GATE}: {cell} {sb}: ' + '; '.join(bad_state[:4])
    return out


# =====================================================================================================================
# the unit and the stage
# =====================================================================================================================

def _exclusion_gate(lst, sb, night):
    """N-1, the stack stage's own checks on a night (tier_sublst.stage_admit and _stack_unit): the two exclusion readers
    agree on (LST, subband, night) (G-M01, raises Refusal), the night is not excluded and Phase 2 did not refuse it. Returns
    (core Exclusions, refusal or None)."""
    from exopipe.phase3.core.exclusions import Admission
    ex, _ = TS.exclusion_readers_agree(lst, sb, [night])
    why = Admission(ex).why(lst, sb, night)
    if why:
        return ex, f'N-1: {lst} {sb} {night}: {why} (core.exclusions): no residual of such a night'
    return ex, None


def _earlier(root, lst, cell, sb, stokes):
    """Every arm-A residual of the night's (subband, Stokes) on disk now: where this unit writes. One left by an earlier
    run where this run writes none would be searched as current (clv15/phase3_sublst_loo.py:190-196 refuses it)."""
    return sorted(p for S in stokes for p in glob.glob(os.path.join(root, lst, cell, sb, S,
                                                                    f'sublst_{cell}_{sb}_{S}_w[0-9]_resid_loo.fits')))


def _inputs(a, plan_files):
    """The inputs of one unit, from its assessment: the night's window stacks and admission records (and stack logs under
    the 'log' evidence), the installed window Masters and their weights records, the plan files, data_decisions.csv."""
    return sorted(p for p in set(a['inputs']) | set(plan_files) | {TS.cfg().paths.DATA_DECISIONS} if os.path.exists(p))


def stand_gates(run, root, lst, cell, sb, stokes, how, plan_files, bare=False):
    """The unit's own gates before it writes, in its order (N-1 the night excluded, the night a Master member, assess:
    N-3 .. N-8 including an excluded weighted constituent of an installed window Master, N-7 no window to subtract), for
    tier_sublst.perhour_done: (refusal or None, the input paths the unit would record). A window Master installed since the
    hour's run adds an input, so the unit runs."""
    night = cell.split('_', 1)[1]
    ex, why = _exclusion_gate(lst, sb, night)
    if why:
        return why, []
    member = master_member(root, lst, sb, night)
    if member:
        return member_why(lst, night, sb, member), []
    a = assess(run, root, lst, cell, sb, stokes, how, ex, bare)
    if a['refuse']:
        return a['refuse'], []
    if not any(it['refuse'] is None for it in a['items']):
        return f'N-7: {cell} {sb}: no window of the night has an installed window Master', []
    return None, _inputs(a, plan_files)


def _unit(run, opts, root, lst, cell, sb, stokes, plan_files, how, part='', waits=None, bare=None):
    night = cell.split('_', 1)[1]
    name = unit_name(lst, night, sb) + part
    if waits:                                                       # the night's Stokes V: recorded as waiting, nothing read
        return run.waits(name, waits, lst=lst, cell=cell, subband=sb, stokes=list(stokes), stage=STAGE)
    if opts.resume and not opts.fresh:
        # --resume: the unit's inputs are what an assessment NOW names (a new window stack, a Master installed since, a
        # changed exclusion list all change the set or a fingerprint); a unit that would refuse now is never skipped
        try:
            ex, excluded = _exclusion_gate(lst, sb, night)
            now = None if excluded else assess(run, root, lst, cell, sb, stokes, how, ex, bool(bare))
        except Refusal:
            now = None
        if now is not None and not now['refuse'] and TS.resume_skip(run, opts, name, _inputs(now, plan_files),
                                                                    [f'{night}/{sb}']):
            return
    if run.upstream_refused(name, lst=lst, cell=cell, subband=sb):   # refused upstream (core/record.py)
        return
    if TS.perhour_stand(run, opts, name, lambda: _earlier(root, lst, cell, sb, stokes), [f'{night}/{sb}'],
                        lambda: stand_gates(run, root, lst, cell, sb, stokes, how, plan_files, bool(bare)),
                        lst=lst, cell=cell, subband=sb, stokes=list(stokes), stage=STAGE, stack_evidence=how):
        return                                                      # the hour's own run made them (a chain retry)
    with run.unit(name, lst=lst, cell=cell, subband=sb, stokes=list(stokes), stage=STAGE, stack_evidence=how) as u:
        ex, excluded = _exclusion_gate(lst, sb, night)
        if excluded:
            u.refuse(excluded)
        member = master_member(root, lst, sb, night)
        if member:
            u.meta['master_member'] = [list(x) for x in member]
            raise NoInput(member_why(lst, night, sb, member))
        u.set_admitted([f'{night}/{sb}'])
        a = assess(run, root, lst, cell, sb, stokes, how, ex, bool(bare))
        for p in _inputs(a, plan_files):
            u.add_input(p)
        if bare and 'V' in stokes:
            u.meta['vcoadd'] = VS.NONE
            u.note(bare)
        for n in a['notes']:
            u.note(n)
        if a['refuse']:
            u.refuse(a['refuse'])
        if not any(it['refuse'] is None for it in a['items']):
            # nothing to write: refused as a whole and BEFORE earlier residuals are moved aside (a refused unit changes
            # nothing under the product root)
            u.refuse(f'N-7: {cell} {sb}: no window of the night has an installed window Master ({len(a["items"])} window '
                     f'stack(s)): ' + '; '.join(it['refuse'] for it in a['items'][:3]))
        TS.clear_earlier(run, opts, u, _earlier(root, lst, cell, sb, stokes), f'{cell} {sb} non-member residuals')
        for it in a['items']:
            u.plan(it['resid'], PRODUCT_CLASS)
        mroot = os.path.join(root, f'{lst}_masters')
        written = []
        try:
            for it in a['items']:
                if it['refuse']:
                    u.refuse_item(it['resid'], it['refuse'], gate=it['gate'])
                    continue
                written.append(write_residual(it, run.commit))
        except BaseException:
            # a unit that fails while writing leaves NO residual of its own behind (a partial set would be read by the
            # wideband and search stages as the night's residuals): only the files THIS process wrote a moment ago, and
            # its own unfinished temporary file (core.fitsio.write_fits writes .<name>.tmp.<pid>, then renames)
            tmp = [os.path.join(os.path.dirname(it['resid']), f'.{os.path.basename(it["resid"])}.tmp.{os.getpid()}')
                   for it in a['items']]
            for p in written + tmp:
                if os.path.lexists(p):
                    os.unlink(p)
            raise
        for p in written:
            u.add_output(p, PRODUCT_CLASS, master_root=mroot)
        mine = {os.path.abspath(p) for p in written}
        failed = [t for t in u.failed_tests() if t.get('path') in mine]
        if failed:
            # N-12: the wideband, tree and search stages take the night's residuals from the directory, so a residual
            # that failed its content test must not stay there, and no partial set either: every residual this unit
            # wrote is removed (the tests stay in the record) and the unit is refused
            for p in written:
                if os.path.lexists(p):
                    os.unlink(p)
            u.outputs[:] = [o for o in u.outputs if o['path'] not in mine]
            u.refuse(f'N-12: {len({t["path"] for t in failed})} of {len(written)} residual(s) failed the content test, e.g. '
                     f'{os.path.basename(failed[0]["path"])}: {failed[0]["name"]} ({failed[0].get("detail") or failed[0].get("value")}); '
                     f'every residual this unit wrote was removed')
        n_written = len(written)
        u.meta.update(residuals=n_written, windows_refused=len(u.refused_items))
        TS.say(f'  {name}: {n_written} residual(s) against the installed window Masters'
               + (f', {len(u.refused_items)} window(s) refused (no installed Master)' if u.refused_items else '')
               + (', nothing subtracted in Stokes V' if bare and 'V' in stokes else ''))


def stage_nonmember(run, opts, sel, root, planned_now=False):
    """The non-member residuals of the selected nights (each named: --epochs / --cells <LST>_<night>). One unit per
    (night, subband) of the night's plan. Returns the number of dry-run refusals."""
    how = stack_evidence_kind()
    bad = 0
    for lst in sel.lsts:
        if lst not in sel.explicit:
            raise Refusal(f'the {STAGE} stage takes named nights (--epochs <LST>_<date>): {lst} was given without one; the '
                          f'residuals of every night of an LST are the batch stage `{BATCH_STAGE}`')
        for cell in sel.cells_of(lst):
            night = cell.split('_', 1)[1]
            key = f'{lst}_{night}'
            try:
                # a night IN the window Masters of every selected subband has no job plan (the stack stage skipped it):
                # no-input, not N-2 (Gregg 2026-11-13)
                every = all_member(root, lst, night, [sb for sb in sel.subbands if sel.scope_ok(cell, sb)])
                if every:
                    why = '; '.join(member_why(lst, night, sb, m) for sb, m in sorted(every.items())[:3])
                    if run.dry_run:
                        TS.say(f'[sublst {STAGE} {key}] NO-INPUT: {why}')
                        continue
                    for sb, m in sorted(every.items()):     # one unit per subband, as when the night has a plan
                        if run.upstream_refused(unit_name(lst, night, sb), lst=lst, cell=cell, subband=sb):
                            continue   # refused by an earlier step of the chain item: recorded, never opened
                        with run.unit(unit_name(lst, night, sb), lst=lst, cell=cell, subband=sb, stage=STAGE) as u:
                            u.meta['master_member'] = [list(x) for x in m]
                            raise NoInput(member_why(lst, night, sb, m))
                    continue
                jobs, files, plan_how = night_plan(run, opts, lst, night, planned_now)
                v_now, v_why, v_bare = (v_plan(root, lst, night, jobs, redo=bool(opts.fresh and opts.supersede))
                                        if 'V' in sel.stokes else (None, {}, None))
            except Refusal as e:
                if run.dry_run:
                    TS.say(f'[sublst {STAGE} {key}] WOULD REFUSE: {e}')
                    bad += 1
                    continue
                if run.upstream_refused(f'{STAGE}_{key}', lst=lst, cell=cell):   # refused upstream (core/record.py)
                    continue
                with run.unit(f'{STAGE}_{key}', lst=lst, cell=cell, stage=STAGE) as u:
                    u.refuse(str(e))
                continue
            if jobs is None:
                TS.say(f'[sublst {STAGE} {key}] jobs: {plan_how}')
                continue
            units = [(c, sb, [S for S in st if S in sel.stokes]) for c, sb, st, _cr in jobs
                     if c == cell and sb in sel.subbands and sel.scope_ok(c, sb)]
            units = [(c, sb, st, '') for c, sb, st in units if st]
            if v_now:                          # its Stokes V has units of its own: they wait, or follow the Stokes I made earlier
                units = [(c, sb, [S], V_PART if S == 'V' else '') for c, sb, st, _p in units for S in st]
            if not units:
                if run.dry_run:
                    TS.say(f'[sublst {STAGE} {key}] NO-INPUT: no job of the night\'s plan in this selection ({plan_how})')
                    continue
                if run.upstream_refused(f'{STAGE}_{key}', lst=lst, cell=cell):   # refused upstream (core/record.py)
                    continue
                with run.unit(f'{STAGE}_{key}', lst=lst, cell=cell, stage=STAGE):
                    raise NoInput(f'no stack job of the night\'s plan in this selection: nothing to subtract ({plan_how})')
                continue
            if run.dry_run:
                TS.say(f'[sublst {STAGE} {key}] {len(units)} unit(s) (plan: {plan_how}; stack evidence: {how}); installed '
                       f'window Masters under {os.path.join(root, lst + "_masters")}'
                       + (f'; Stokes V: {v_bare}' if v_bare else ''))
                for c, sb, st, part in units:
                    if part and v_now == VS.WAITING:
                        TS.say(f'    {unit_name(lst, night, sb)}{part}: WOULD WAIT: {v_why.get(sb) or next(iter(v_why.values()))}')
                        continue
                    try:
                        ex, why = _exclusion_gate(lst, sb, night)
                        member = None if why else master_member(root, lst, sb, night)     # N-1 checked just above
                        if member:
                            TS.say(f'    {unit_name(lst, night, sb)}: NO-INPUT: {member_why(lst, night, sb, member)}')
                            continue
                        a = None if why else assess(run, root, lst, c, sb, st, how, ex, bool(v_bare))
                        why = why or a['refuse']
                        old = _earlier(root, lst, c, sb, st)
                        if (not why and old and opts.resume and not opts.fresh
                                and run.resume_check(unit_name(lst, night, sb) + part, inputs=_inputs(a, files),
                                                     admitted=[f'{night}/{sb}'])[0]):
                            TS.say(f'    {unit_name(lst, night, sb)}: valid by its record, WOULD BE SKIPPED (--resume)')
                            continue                         # what the real run does (tier_sublst.resume_skip)
                        try:                                 # what the real run does (tier_sublst.perhour_stand)
                            stands = bool(not why and old and TS.perhour_done(
                                run, opts, unit_name(lst, night, sb) + part, old, [f'{night}/{sb}'],
                                lambda: stand_gates(run, root, lst, c, sb, st, how, files, bool(v_bare))))
                        except Exception:                    # noqa: BLE001 - a failed read: the real run runs the unit too
                            stands = False
                        if stands:
                            TS.say(f'    {unit_name(lst, night, sb)}: done by the hour\'s own run, WOULD STAND')
                            continue
                        if not why and old and not (opts.fresh and opts.supersede):
                            why = f'N-11 (G-S01): {len(old)} residual(s) of an earlier run, e.g. {old[0]} (no --fresh --supersede)'
                    except Refusal as e:
                        a, why = None, str(e)
                    if why:
                        bad += 1
                        TS.say(f'    {unit_name(lst, night, sb)}: WOULD REFUSE: {why}')
                    else:
                        n_ref = sum(1 for it in a['items'] if it['refuse'])
                        TS.say(f'    {unit_name(lst, night, sb)} Stokes {",".join(st)}: {len(a["items"]) - n_ref} residual(s) '
                               f'to write' + (f', {n_ref} window(s) WOULD BE REFUSED (no installed Master)' if n_ref else ''))
                continue
            if v_now:
                VS.write_note(root, lst, night, v_now, run.run_id, v_why or None, keep=[os.path.join(root, lst, cell)])
            waits = {sb: v_why.get(sb) or next(iter(v_why.values())) for _c, sb, _st, part in units
                     if part and v_now == VS.WAITING}
            TS.pool_map(lambda x: _unit(run, opts, root, lst, x[0], x[1], x[2], files, how, x[3], waits.get(x[1]) if x[3] else None,
                                          v_bare),
                        units, opts.workers or TS._sec().PARALLEL[STAGE], run, lambda x: unit_name(lst, night, x[1]) + x[3])
    return bad


# =====================================================================================================================
# per-hour interface (frames --tier sublst imports this; keep the signature stable)
# =====================================================================================================================

def nonmember_night(run, lst, night, sublst_root=None, subbands=None, stokes=('I', 'V'), workers=None, fresh=False,
                    supersede=None, resume=False, stack_planned=False):
    """The arm-A residuals of ONE night that is not in the installed window Masters of its LST hour (DESIGN 12.1 per-hour
    work): one unit nonmember_<LST>_<night>_<sb> per subband of the night's plan, records under the caller's step.

    run          the caller's record.Run (its step names the records; its dry_run prints the plan and writes nothing)
    lst, night   '09h', '2024-12-29'
    sublst_root  the sub-LST product root (default run.out_root): holds <LST>/ (the night's stacks) and <LST>_masters/
    subbands     subset of instrument.ALL_SUBBANDS (default all); stokes ('I', 'V') or one of them
    workers      units at once (default masters_sublst.PARALLEL['nonmember'])
    fresh, supersede, resume   as the common flags (--fresh --supersede TAG moves earlier residuals; --resume by record)
    stack_planned  the caller runs the stack stage in the same invocation (a dry run then has no plan to show yet)
    Returns {'units': [unit names of this night in this run], 'would_refuse': dry-run refusals}. Raises record.Refusal (dry
    run too) when an in-place literal differs from its config mirror or a never-waivable test is waived - the start-up
    checks of `masters --tier sublst`, as tier_sublst.stack_night makes them (the Masters are the in-place loo's)."""
    from exopipe.phase3.core import cells as CL
    CL.parse_epoch(f'{lst}_{night}')
    TS.clear_p3_env()
    viol = TS.mirror_violations()
    if viol or TS.waiver_problem(run):
        raise Refusal(('config differs from the in-place code it mirrors: ' + '; '.join(viol)) if viol
                      else TS.waiver_problem(run))
    opts = TS.Opts(fresh=fresh, supersede=supersede, resume=resume, workers=workers)
    sel = TS.Selection.one_night(lst, night, subbands, stokes)
    bad = stage_nonmember(run, opts, sel, sublst_root or run.out_root, planned_now=bool(stack_planned))
    return {'units': [u.name for u in run.units if u.name.startswith(f'{STAGE}_{lst}_{night}')], 'would_refuse': bad}


# =====================================================================================================================
# the non-member nights list: one night put on it (stage nonmember-list; per hour, on request)
# =====================================================================================================================
# The list (tier_sublst.nonmember_file: <paths.OPS_ROOT>/sublst_nonmember_nights.txt, 'LST NIGHT' per line) is the ONE
# switch that admits a night without a usable qa3_scale in the frozen deep weights: production's launchers, stacker,
# leave-one-out, refine and tree builder read it in place, and so does tier_sublst.admit_plan. A night observed after the
# deep weights were frozen has no row there, so the per-hour chain puts it on the list in this one explicit step (agreed
# with the refactor chat 2026-11-13; ruling: nights not in a Master are searched as non-members against the frozen
# Masters, Gregg 2026-11-12). The step
#   L-1 refuses a night excluded in data_decisions.csv, or refused by Phase 2, in every subband it reads (exclusion is
#       absolute); such a subband never counts as a reason to list the night;
#   L-2 reads each subband's frozen weights and writes nothing when every subband has a usable qa3_scale ('not needed':
#       the stack admission takes such a night without the list). A listed night with member rows in some subbands is
#       the normal state (the list is per night, membership per subband; production's readers subtract the weighted
#       nights themselves), so member rows are recorded, never refused;
#   L-3 refuses a night without a cube directory holding a COMPLETE manifest under the cube roots (nothing to stack: no
#       line for a mistyped night or a cube still being written);
#   L-4 appends under an exclusive flock on the list, once (a line already there is not added twice): one '#' line of
#       provenance and then the exact 'LST NIGHT' line. The file is never rewritten and never created here;
#   L-5 refuses to write where this run may not: under a production root while paths.PRODUCTION_WRITES is False (unless
#       the run's per-hour allowance key names the list as an exact file of paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES), or
#       outside the write guard's roots in a parity run, or under a production root from a run whose --out is under no
#       production root (a test or scratch run) - unless the night is already listed (nothing to write);
#   L-6 reads the list back through tier_sublst.nonmember_nights (the parser of production's readers) and refuses when
#       the night is not on it.
# Removal of a line stays a deliberate act by hand; nothing here removes one.
# Output (the unit's product, so a batch reader can see why a night is listed): <out>/_plans/nonmember_list_<LST>_<night>.json
# [sublst_nonmember_list_record] - the list and its sha256 before and after, the action ('append', 'already-listed',
# 'not-needed'), the reason, UTC, the ruling, and per subband the frozen weights file, its sha256, row or no row,
# qa3_scale, in_master, excluded. A later run of the unit keeps the record of the run that appended ('appended_by').
LIST_STAGE = 'nonmember-list'
LIST_CLASS = 'sublst_nonmember_list_record'
LIST_RULING = 'R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS'


def list_unit_name(lst, night):
    return f'{LIST_STAGE}_{lst}_{night}'


def list_record_path(out_root, lst, night):
    return os.path.join(out_root, '_plans', f'nonmember_list_{lst}_{night}.json')


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def weights_state(lst, sb, night):
    """What the frozen deep weights of (LST, subband) hold for the night: {'subband', 'weights' (the file), 'sha256' (None:
    no file), 'row' (a row of the night exists), 'qa3_scale' and 'in_master' (the row's text), 'usable'}. 'usable' is the
    stack admission's own test (tier_sublst.admit_plan, sublst_run_lst_nocat.sh:177): a qa3_scale that reads as a number
    above masters_sublst.QA3_ADMIT_FLOOR; the last row of the night decides, as there."""
    wp = TS.frozen_weights(lst, sb)
    st = dict(subband=sb, weights=wp, sha256=None, row=False, qa3_scale=None, in_master=None, usable=False)
    try:
        with open(wp, newline='') as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return st
    st['sha256'] = _sha256(wp)
    dc = None
    for r in rows:
        if r.get('date') == night:
            st.update(row=True, qa3_scale=r.get('qa3_scale'), in_master=r.get('in_master'))
            try:
                dc = float(r['qa3_scale'])
            except (KeyError, ValueError, TypeError):
                dc = None
    st['usable'] = not (dc is None or not (dc == dc) or dc <= TS._sec().QA3_ADMIT_FLOOR)
    return st


def _listed(text, lst, night):
    """A line of (LST, night) in the list's text - the test of production's parser (phase3_sublst_loo.nonmember_nights)."""
    for ln in text.splitlines():
        p = ln.split()
        if len(p) >= 2 and not ln.startswith('#') and p[0] == lst and p[1] == night:
            return True
    return False


def append_list_line(path, lst, night, why, audit=None):
    """L-4: append '# <why>' and '<LST> <night>' to the list under an exclusive flock, unless a line of the night is there.
    Opened for append (every write lands at the end; the file is never rewritten, never created: a missing list raises
    Refusal); a missing final newline is completed first. Returns True when the line was written. ``audit``: a dict that
    receives 'sha256_before' and 'sha256_after' of the list, both taken while the lock is held (so the pair brackets this
    writer's own bytes and no other writer's)."""
    import fcntl
    if not os.path.isfile(path):
        raise Refusal(f'L-4: the non-member nights list {path} does not exist: this step appends to the list production '
                      f'reads and never creates one')
    with open(path, 'a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            text = f.read()
            if audit is not None:
                audit['sha256_before'] = audit['sha256_after'] = _sha256(path)
            if _listed(text, lst, night):
                return False
            f.write(('' if not text or text.endswith('\n') else '\n') + f'# {why}\n{lst} {night}\n')
            f.flush()
            os.fsync(f.fileno())
            if audit is not None:
                audit['sha256_after'] = _sha256(path)
            return True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def write_refusal(path, out_root=None):
    """L-5: why this run may not write the list, or None. ``out_root``: the run's --out; a run whose own products go
    outside the production roots (a test or scratch run) never writes a list under one, whatever PRODUCTION_WRITES says."""
    from exopipe.phase3.core import guard
    from exopipe.phase3.lib.masters import deep_inplace
    if guard.active() and not guard.is_allowed(path):
        return f'{path} is outside the write guard\'s roots (a parity run never writes a production list)'
    root = deep_inplace.is_production_path(path)
    # the flag, or the run's per-hour allowance key (the list is under paths.OPS_ROOT: opened only as an exact file of
    # paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES; R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED)
    if root and not TS.cfg().run_writes_allowed(path):
        return (f'{path} is under the production root {root}, paths.PRODUCTION_WRITES is False (refactor window) and '
                f'paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES does not open it to {TS.cfg().allow_key!r}')
    if root and out_root is not None and not deep_inplace.is_production_path(out_root):
        return (f'{path} is under the production root {root} and this run writes its products to {out_root}, which is '
                f'under no production root (a test or scratch run never changes the list production reads)')
    return None


def cube_dir_complete(d):
    """A cube directory the stack admission can take cubes from: its MANIFEST.txt holds a COMPLETE line (the directory
    half of tier_sublst.admit_plan's cube test, sublst_run_lst_nocat.sh; the per-subband half - a flowed cube with a
    Master - stays with the admission, which names every subband it leaves out)."""
    try:
        with open(os.path.join(d, 'MANIFEST.txt')) as f:
            return any(ln.startswith('COMPLETE') for ln in f)
    except OSError:
        return False


def list_assess(lst, night, subbands=None, out_root=None):
    """Everything the step decides from, read only: {'path', 'listed', 'states' (weights_state per subband, with
    'excluded'), 'need' (subbands that are not excluded and have no usable qa3_scale), 'cubes' (cube directories of the
    night with a COMPLETE manifest), 'action', 'refuse'}. action: 'refuse', 'not-needed', 'already-listed' or 'append'.
    ``subbands``: None = every subband (what the stage passes: a line of the list switches the admission of the night in
    every subband, so a narrower read would decide from part of what the line changes; tests pass a subset).
    ``out_root``: the run's --out, for L-5. Raises Refusal when the two exclusion readers disagree (G-M01)."""
    from exopipe.phase3.core.exclusions import Admission
    cell = f'{lst}_{night}'
    path = TS.nonmember_file()
    states = []
    for sb in (subbands or TS.subbands()):
        st = weights_state(lst, sb, night)
        ex, _ = TS.exclusion_readers_agree(lst, sb, [night])
        st['excluded'] = Admission(ex).is_excluded(lst, sb, night)
        states.append(st)
    need = [st['subband'] for st in states if not st['excluded'] and not st['usable']]
    cubes = [d for d in (os.path.join(TS.cube_root(), cell), os.path.join(TS.deepflow_root(), cell))
             if cube_dir_complete(d)]
    listed = night in TS.nonmember_nights(lst)
    a = dict(path=path, listed=listed, states=states, need=need, cubes=cubes, refuse=None)
    if states and all(st['excluded'] for st in states):
        a['refuse'] = (f'L-1: {lst} {night} is excluded in data_decisions.csv, or refused by Phase 2, in every subband read '
                       f'({len(states)}): exclusion is absolute - an excluded night is never listed')
    elif not need:
        a['action'] = 'not-needed'
    elif listed:
        a['action'] = 'already-listed'
    elif not cubes:
        a['refuse'] = (f'L-3: no cube directory of {cell} with a COMPLETE manifest under {TS.cube_root()} or '
                       f'{TS.deepflow_root()}: nothing to stack, no line added')
    elif not os.path.isfile(path):
        a['refuse'] = (f'L-4: the non-member nights list {path} does not exist: this step appends to the list production '
                       f'reads and never creates one')
    else:
        why = write_refusal(path, out_root)
        if why:
            a['refuse'] = (f'L-5: {lst} {night} needs a line in the non-member nights list ({len(need)} subband(s) '
                           f'without a usable qa3_scale in the frozen deep weights, e.g. {need[0]}) and this run may '
                           f'not write it: {why}')
        else:
            a['action'] = 'append'
    if a['refuse']:
        a['action'] = 'refuse'
    return a


def _list_summary(a, lst, night):
    n_row = sum(1 for st in a['states'] if st['row'])
    n_exc = sum(1 for st in a['states'] if st['excluded'])
    return (f'{lst} {night}: {len(a["states"])} subband(s) read, {n_row} with a row in the frozen deep weights, '
            f'{len(a["need"])} without a usable qa3_scale' + (f' ({",".join(a["need"])})' if a['need'] else '')
            + (f', {n_exc} excluded' if n_exc else '') + f'; list {a["path"]}: '
            + ('holds the night' if a['listed'] else 'does not hold the night'))


def list_night(run, lst, night, subbands=None):
    """Stage nonmember-list for ONE night (frames --tier sublst imports this): put the night on the non-member nights
    list when the stack admission needs it there (rules L-1 .. L-6 above). One unit nonmember-list_<LST>_<night>; its
    record holds what was read and done (meta 'nonmember_list': the list and its sha256 before and after, the action, the
    reason, UTC, and per subband the frozen weights file, its sha256, row or no row, qa3_scale, in_master, excluded).
    A dry run prints the plan and writes nothing. Returns {'unit', 'action', 'would_refuse'}."""
    import time
    from exopipe.phase3.core import cells as CL
    CL.parse_epoch(f'{lst}_{night}')
    TS.clear_p3_env()
    viol = TS.mirror_violations()                    # the list's path is a mirrored literal of the in-place readers
    if viol:
        raise Refusal('config differs from the in-place code it mirrors: ' + '; '.join(viol))
    name = list_unit_name(lst, night)
    if run.dry_run:
        try:
            a = list_assess(lst, night, subbands, run.out_root)
        except Refusal as e:
            TS.say(f'[sublst {LIST_STAGE} {lst}_{night}] WOULD REFUSE: {e}')
            return {'unit': name, 'action': 'refuse', 'would_refuse': 1}
        TS.say(f'[sublst {LIST_STAGE} {lst}_{night}] {_list_summary(a, lst, night)}')
        TS.say(f'    {name}: ' + {'refuse': f'WOULD REFUSE: {a["refuse"]}',
                                 'not-needed': 'not needed (every subband read has a usable qa3_scale or is excluded): '
                                               'nothing would be written',
                                 'already-listed': 'already listed: nothing would be written',
                                 'append': f'WOULD APPEND "{lst} {night}" to {a["path"]} (a dry run writes nothing: '
                                           f'a stack stage planned in the same dry run reads the list as it is now)'}
               [a['action']])
        return {'unit': name, 'action': a['action'], 'would_refuse': int(a['action'] == 'refuse')}
    action = 'refuse'                                # a refusal ends the unit's block: the unit record holds the reason
    with run.unit(name, lst=lst, night=night, stage=LIST_STAGE) as u:
        a = list_assess(lst, night, subbands, run.out_root)
        u.set_admitted([night])
        for p in [a['path']] + [st['weights'] for st in a['states']]:
            if os.path.exists(p):
                u.add_input(p)
        utc = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        reason = (f'no usable qa3_scale in the frozen deep weights at {",".join(a["need"])}' if a['need'] else
                  'every subband read has a usable qa3_scale in the frozen deep weights or is excluded')
        meta = dict(lst=lst, night=night, unit=name, list=a['path'],
                    sha256_before=_sha256(a['path']) if os.path.isfile(a['path']) else None,
                    action=a['action'], reason=reason, utc=utc, ruling=LIST_RULING, cubes=a['cubes'], subbands=a['states'])
        u.meta['nonmember_list'] = meta
        out = list_record_path(run.out_root, lst, night)
        u.note(_list_summary(a, lst, night))
        if a['refuse']:
            u.refuse(a['refuse'])
        if a['action'] == 'append':
            audit = {}
            wrote = append_list_line(a['path'], lst, night,
                                     f'{lst} {night}: added {utc} by exopipe3 {LIST_STAGE} (unit {name}): {reason}; '
                                     f'{LIST_RULING}', audit=audit)
            meta['action'] = 'append' if wrote else 'already-listed'      # another writer added it under the lock
            meta.update(audit)                                            # both hashes taken while the lock was held
            u.note(f'appended "{lst} {night}" to {a["path"]}' if wrote else
                   f'"{lst} {night}" was added to {a["path"]} by another writer meanwhile: nothing written')
        else:
            u.note({'not-needed': 'not needed: nothing written (the stack admission takes the night without the list)',
                    'already-listed': 'already listed: nothing written'}[a['action']])
        if meta['action'] != 'not-needed':
            ok = night in TS.nonmember_nights(lst)                        # L-6: through the readers' own parser
            u.check('nonmember_list.read_back', ok, detail=f'{lst} {night} in {a["path"]} by tier_sublst.nonmember_nights')
            if not ok:
                u.refuse(f'L-6: {lst} {night} is not on {a["path"]} when read back through the readers\' parser')
        prev = {}
        if os.path.isfile(out):                      # the record of the run that appended outlives later runs of the unit
            try:
                import json
                with open(out) as f:
                    prev = json.load(f)
            except (OSError, ValueError):
                prev = {}
        by = prev if prev.get('action') == 'append' else prev.get('appended_by')
        if by and meta['action'] != 'append':
            meta['appended_by'] = {k: v for k, v in by.items() if k != 'appended_by'}
        record.atomic_write_json(out, meta, place=True)     # a product, not a unit record: placed (core/placement.py)
        u.add_output(out, LIST_CLASS, lst=lst)
        action = meta['action']
        TS.say(f'[sublst {LIST_STAGE} {lst}_{night}] {action}: {reason}')
    return {'unit': name, 'action': action, 'would_refuse': 0}
