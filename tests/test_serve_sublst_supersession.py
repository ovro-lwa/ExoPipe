#!/usr/bin/env python3
"""Data-free tests of F2 of DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION in the
per-hour chain's serve (`serve --tier sublst --epochs <item>`, key 'serve:sublst:epoch'; lib/serve/sublst_build.py
item_supersession): before G8 the --epochs item's night pass index is compared with the present 10-minute grouping, as
the pages of that night compare it. A superseded item ends the build no-input ("superseded by grouping <sha1>")
before any reader hold and before G8; an item at the present grouping goes on to them; an item whose catalog pass
ended no-input (no index) is recorded and goes on; an item with neither REFUSES (G8s); a grouping being replaced is
read again under the items' lock; a follow-up build of the coalescing slot is not the item's own and is not compared.
The worlds are those of tests/test_pages_night_index.py (temporary directories under TMPDIR). Run:
python tests/test_serve_sublst_supersession.py, or pytest.
"""
import json
import os
import sys
import types

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exopipe.phase3.config import CFG                     # noqa: E402
from exopipe.phase3.core import record                    # noqa: E402
from exopipe.phase3.core.record import Refusal            # noqa: E402
from exopipe.phase3.lib.catalog import incremental_sublst as IS   # noqa: E402
from exopipe.phase3.lib.serve import sublst_build as SB   # noqa: E402
import test_pages_night_index as PNI                      # noqa: E402

A, B = PNI.A_ITEM, PNI.B_ITEM


def _plan(items, follow_up=False, lsts=('06h',)):
    return types.SimpleNamespace(items=list(items), follow_up=follow_up, lsts=list(lsts), run_name='Run_SLSTB',
                                 U='/nonexistent/Run_SLSTB', parity=False)


def _view(w, item, L='06h'):
    w.index(item, {L: ('view', w.view(item, L), 's6', True)}, '2026-12-18T01:00:00Z')


def test_the_night_directory_is_the_pages_one():
    """The serve reads the index where the pages of the night read it (incremental_sublst.night_dir = the pages'
    night directory)."""
    w = PNI.World('srv_nd')
    try:
        with w.ctx():
            assert IS.night_dir(*A) == w.night_dir(A), (IS.night_dir(*A), w.night_dir(A))
    finally:
        w.close()


def test_item_supersession_rules():
    """Not compared without --epochs or in a follow-up build (the meta says why); an item at the present grouping goes
    on; after a regroup the item is superseded by the new grouping's sha1; two items end no-input only when both are
    superseded; an item whose catalog pass ended no-input is recorded and goes on; neither index nor that record
    REFUSES (G8s)."""
    w = PNI.World('srv_rules')
    try:
        with w.ctx():
            why, meta = SB.item_supersession(_plan([]))
            assert why is None and meta['checked'] is False and 'no --epochs item' in meta['why'], meta
            why, meta = SB.item_supersession(_plan([A], follow_up=True))
            assert why is None and meta['checked'] is False and 'follow-up' in meta['why'], meta
            _view(w, A)
            why, meta = SB.item_supersession(_plan([A]))
            assert why is None and meta['items'][0]['detail'] == 'at the present grouping', meta
            _view(w, B)
            t2 = w.regroup('g2')
            why, meta = SB.item_supersession(_plan([A]))
            assert why and why.startswith(f'{A[0]}_{A[1]}: superseded by grouping {t2["I"]["sha1"]}'), why
            assert 'nothing served by this item' in why and meta['items'][0]['superseded'] is True, meta
            _view(w, B)                                                     # B's pass, written after the regroup
            why, meta = SB.item_supersession(_plan([A, B]))
            assert why is None and [r['superseded'] for r in meta['items']] == [True, False], meta
            C = PNI.C_ITEM
            nd = IS.night_dir(*C)
            try:
                SB.item_supersession(_plan([C]))
                raise AssertionError('no refusal')
            except Refusal as e:
                assert str(e).startswith(f'G8s {C[0]}_{C[1]}: ') and 'holds no hour_views.json' in str(e), e
            p = record.record_path(nd, 'catalog', f'{C[0]}_{CFG.pages_sublst.ARM}.frozen-state')
            PNI.put(p, json.dumps(dict(status='no-input', reason='the night is in the all-nights catalog directory')))
            why, meta = SB.item_supersession(_plan([C]))
            assert why is None and meta['items'][0]['index'] is None and 'ended no-input' in meta['items'][0]['detail']
            why, meta = SB.item_supersession(_plan([A, C]))                 # A superseded, C has no index
            assert why and why.startswith(f'{A[0]}_{A[1]}: superseded'), (why, meta)
    finally:
        w.close()


def test_the_build_ends_no_input_before_any_hold_and_g8():
    """build_stage: a superseded item ends the build unit no-input with the reason, before pin_lsts (the reader holds)
    and generation_mix (G8) are reached; an item at the present grouping reaches them (stand-ins that refuse)."""
    w = PNI.World('srv_build')
    try:
        reached = []

        def pins(plan, u, held):
            reached.append('pins')
            raise Refusal('PINS reached')

        def mix(lsts):
            reached.append('G8')
            return []
        with w.ctx(), PNI.patched((SB, 'pin_lsts', pins), (SB, 'generation_mix', mix),
                                  (SB.flow, 'excl_note', lambda u, tier=None: None)):
            _view(w, A)
            run = PNI._Run(w.OUT)
            SB.build_stage(run, _plan([A]))
            u = run.units[-1]
            assert (u.status, u.reason, reached) == ('refused', 'PINS reached', ['pins']), (u.status, u.reason)
            assert u.meta['supersession']['items'][0]['superseded'] is False, u.meta
            t2 = w.regroup('g2')
            reached.clear()
            SB.build_stage(run, _plan([A]))
            u = run.units[-1]
            assert u.status == 'no-input' and f'superseded by grouping {t2["I"]["sha1"]}' in u.reason, u.reason
            assert reached == [] and u.meta['supersession']['items'][0]['superseded'] is True, (reached, u.meta)
    finally:
        w.close()


def test_a_grouping_being_replaced_is_read_under_the_lock():
    """A grouping whose tables changed since their record is read again under the items' lock: once the grouping run
    recorded them and released the lock the item is superseded; still changed under the lock, G8s REFUSES."""
    w = PNI.World('srv_mid')
    try:
        with w.ctx():
            _view(w, A)
            t2 = w.regroup('g2', record=False)
            PNI.hold_lock(w, 1.0, lambda: w.record('g2', t2))
            why, _meta = SB.item_supersession(_plan([A]))
            assert why and f'superseded by grouping {t2["I"]["sha1"]}' in why, why
            w.regroup('g3', record=False)
            try:
                SB.item_supersession(_plan([A]))
                raise AssertionError('no refusal')
            except Refusal as e:
                assert str(e).startswith('G8s ') and 'changed since its grouping run recorded it' in str(e), e
    finally:
        w.close()


def test_the_invocations_build_is_the_items_and_a_follow_up_is_not():
    """run() gives the plan its --epochs items as the invocation's own (follow_up False); a follow-up plan of the
    coalescing slot (_fresh_plan) carries the items with follow_up True, so a superseded item's follow-up still serves
    the requests that arrived while it built."""
    seen = []
    args = types.SimpleNamespace(epochs=f'{A[0]}_{A[1]}')
    plan = types.SimpleNamespace(gates=[])

    def coalesced(a, r, p, stages, body):
        seen.append((list(p.items), p.follow_up))
    with PNI.patched((SB, 'coalesced', coalesced)):
        SB.run(args, None, plan, ('build',))
    from exopipe.phase3.lib.serve import plan as planmod
    with PNI.patched((planmod, 'make', lambda a, out: types.SimpleNamespace(gates=[]))):
        p2 = SB._fresh_plan(args, types.SimpleNamespace(out_root='/x'))
    assert seen == [([A], False)] and (p2.items, p2.follow_up) == ([A], True), (seen, p2)


def main(argv):
    tests = [(n, f) for n, f in globals().items() if n.startswith('test_') and callable(f) and (not argv or n in argv)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f'PASS {n}')
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL {n}: {type(e).__name__}: {str(e)[:600]}')
    print(f'{len(tests) - failed} of {len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
