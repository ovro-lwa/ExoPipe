"""The nights whose Stokes V waits for co-adds of their own calibration, read from what the hour's steps left (`exopipe3 run
waiting`, and the item list `waiting:<LST>` of `run submit --chain epoch-v`). Reads only.

One-hour images: the cells whose admissions.csv says the night's Stokes V waits (admit_stages.v_waiting). 10-minute images: the
night's note (core/v_state.py V_WAITING.json) and its window stacks. Each night has one state:
  READY    every V co-add it needs is installed with the night's calibration, or nothing is subtracted from such a night (config
           masters_admit.V_OTHER_STATE 'none': a night that began to wait before that ruling): `run submit --chain epoch-v` can run it
  WAITING  neither
  MEMBER   the night is one of the nights of an installed V co-add: subtracted from it, it would subtract part of itself. Its V
           residuals are made without the night itself by the batch steps: 10-minute with the V Masters (masters/tier_sublst.py,
           "New 10-minute Stokes V Masters"), one-hour masters and search --tier deep --cells
A header, record or note that cannot be read REFUSES the LST."""
import glob
import os

from exopipe.phase3.core import v_state as VS

READY, WAITING, MEMBER = 'ready', 'waiting', 'member'


def nights(lst):
    """[{item, state, waits: [what waits], why, keep: [stack folder]}] of the LST's waiting nights, by date."""
    from astropy.io import fits
    from exopipe.phase3.lib.masters import admit as A, admit_stages as AS, coadd as co, sublst_nonmember as N, tier_sublst as TS
    root, deep = TS.cfg().paths.SUBLST_ROOT, {}
    for p in sorted(glob.glob(os.path.join(TS.cfg().paths.COADD_SB_ROOT, f'{lst}_*', 'coadd_final', A.ADMISSIONS))):
        cd = os.path.dirname(os.path.dirname(p))
        for d, row in AS.v_waiting(cd).items():
            deep.setdefault(d, {})[cd] = row
    out = []
    for d in sorted(set(deep) | VS.noted_nights(root, lst)):
        waits, still, member = [], [], []
        for cd, row in sorted(deep.get(d, {}).items()):
            cell = os.path.basename(cd)
            sc = cell.split('_', 1)[1]
            m_v = os.path.join(cd, 'coadd_final', f'V_deep_Taper_R0_{sc}.fits')
            waits.append(cell)
            if os.path.exists(m_v) and d in co._constituent_dates(fits.getheader(m_v)):
                member.append(f'a member of the V Master {m_v}')
            elif not AS.v_owed(cd, sc, [d]):                          # why now: another co-add than the row names may hold it up
                still.append(os.path.exists(m_v) and AS.v_wait(row['v_image'], m_v, cell, d, prov=AS.v_provisional(cd, sc))
                             or row['v_products'])
        note = VS.read_note(root, lst, d) or {}
        if note.get('state') == VS.WAITING:
            cell = f'{lst}_{d}'
            sbs = sorted({w.split(os.sep)[-3] for w in glob.glob(os.path.join(root, lst, cell, '*', 'V', f'sublst_{cell}_*_V_w[0-9].fits'))})
            waits += [f'10-minute {sb}' for sb in sbs]
            _state, why = N.v_night(root, lst, d, [(cell, sb, ['V'], None) for sb in sbs])
            for sb in sbs:
                m = [x for x in N.master_member(root, lst, sb, d) if x[0] == 'V']
                if m:
                    member.append(f'a member of the 10-minute V Masters of {sb}')
                elif sb in why:
                    still.append(why[sb])
        out.append(dict(item=f'{lst}_{d}', state=MEMBER if member else WAITING if still else READY, waits=waits,
                        why=(member or still or ['every V co-add it needs is installed with its calibration, or nothing is subtracted '
                                                 'where one is not'])[0],
                        keep=note.get('keep') or []))
    return out


def ready_items(lst):
    """The items of the LST that can run now ('waiting:<LST>' of an item list); none is a ValueError that says what waits."""
    rows = nights(lst)
    items = [r['item'] for r in rows if r['state'] == READY]
    if not items:
        raise ValueError(f'waiting:{lst}: no night of {lst} can run its Stokes V now ({len(rows)} listed by `exopipe3 run waiting`)')
    return items
