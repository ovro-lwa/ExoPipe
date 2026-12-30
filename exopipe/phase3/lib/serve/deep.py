"""serve --tier deep (review pages p8766/p8768 on the two-port server; inspection: the greenlit entries on its inspection
listener, the former twins' ports 8796/8797 their inspection_legacy_port): views -> test -> carry -> start -> hub -> verify
(+ page-index alone). THE MULTIPLES PAGES p8772/p8773 (twins 8793/8794) ARE RETIRED under the one multiples rule
(lib/serve/retired.py, Gregg 2026-10-27): only a parity serve, which reproduces production's pages, has them.

views  (unit deep_<run>_views)  the parity mirror (parity only); the pages merge must be current (views.deep_merge_current:
       pages owns the review_dir merge, decision 6 group 12); then THE PUBLISH MARKER on the served run (register.set_hold,
       <run>/PUBLISH_IN_PROGRESS.txt, production's deep publish marker; one that stands is kept): a page built while this serve
       rewrites the run in place shows its text (with serve.TWO_PORT_PUBLISH_HOLD the server keeps the run's pages on their
       builds instead) until the run's registration removes it; per selected singles Stokes: section the wb/sb tier queues
       (p3s3_serve_tier.sh:13-32), p3s3_stokes_queue.py in place (p3s3_serve_stokes.sh:11), the per-Stokes view
       (p3s3_serve_stokes.sh:15-55, review_dir per serve.DEEP_VIEW_REVIEW_DIR). Where the multiples pages are retired: the
       page's multiples chain, queue_p3s3_<S>_multi.txt, from the one rule's flag (retired.chain_queue), and the fork's
       products removed from the snapshot (retired.retire_fork). In a parity serve per selected multiples Stokes: the fork
       queue and view (p3s3_serve_multiples.sh:14-131; G3 refuses that page only) and multiples_fork.py served <S> in place
       (G4, p3s3_serve_multiples.sh:136-137). Outputs: served_queue, served_view (content tests run on write).
test   (unit deep_<run>_test)   G1, G17 per page (serve.EXCLUSION_GATE_TIERS), the content tests again, the
       App probe of every page (expected index sources; an unexplained 404 refuses the page).
carry  (unit deep_<run>_carry, only with --carry-from)  journals.deep_carry(OLD, U), in process (G18).
start  (unit deep_<run>_register, then one unit per page, then deep_<run>_register_warm)  the ONE registration of the pages
       that passed (flow.register_pages: G16 / G13 server check, the publish marker removed, register.write - class
       page_registration; the retired pages leave the registry in the same change), then each page's build state (G24 build
       failed, G16 no progress / held, G13 replaced) and its served_page record, then the inspection pages built before
       requested once (deep_reregister_after_publish_20261031.py, p3s3_serve_stokes.sh with P3S3_NO_SERVER=1: no server
       of its own).
       Before the registry lock, the run's page index (flow.build_page_index, class detections_index; kept when current; built
       under the standing publish marker, lifted in the lock as before): a failure refuses the registration, the marker stands.
page-index (unit deep_<run>_page_index; only without start)  build_detections_index.py --run U on the served run.
hub    (unit deep_<run>_hub)     build_review_hub.py --set per served page (locked; parity: planned); the retired pages'
       hub rows removed once none of them is registered any more.
verify (unit deep_<run>_verify)  the served_page tests now.

THE VERSIONED DEEP RUN (lib/serve/versions.py, the pointer of the sub-LST runs; plan/CUTOVER_REMAINING_20261124.md row 8):
production rewrites the served deep run in place while its pages read it (the publish marker says so). Once converted, U is
a pointer to a sealed version, R/work/<name> (R = versions.root_of(U)) is the WORK DIRECTORY every writer step of the run
writes (catalog, forced catflux, pages: cli.main and the steps resolve U through versions.writable, holding its writer lock
SHARED while they run - also before the conversion, for a run in the deep served-run root: versions.convertible), and a
serve publishes a NEW VERSION:
convert (unit deep_<run>_convert; only when named, once)  under the run's writer lock held EXCLUSIVE from the clone to the
       switch (versions.writer_lock: it waits for every writer step, G32 after serve.WRITER_LOCK_WAIT_S; a writer step that
       starts meanwhile resolves U after it, so it writes the work directory): the legacy run cloned as a version
       (versions.snapshot: its manifest read once, then a copy-on-write clone), its page index, sealed (the clone tested
       against that manifest, nothing may differ; G33: no served file names the work directory), then - under the journal locks,
       the journal directories listed again until none is new - U switched to it with the legacy directory moved to the
       work directory (versions.switch to_work) and the journal lines written on it since the clone appended; a journal
       begun on it across the switch is caught up under its own lock. Every later serve publishes as below.
snapshot (unit deep_<run>_snapshot)  the owed catch-up first (sublst_build.catchup_stage); the work directory cloned as a
       new unsealed version (versions.snapshot: under the writer lock, exclusive - no writer step writes it meanwhile - its
       manifest read ONCE and the clone made; never rewritten: a log keeps the path its writer was given); the served
       version's judgement journals (versions.journal_dirs) copied into it under the journal locks.
       THE ADDED NIGHTS (lib/pages/overlay_deep.py): the tables and pages that the per-hour chain made of the nights added to
       the all-nights pass, beside the frozen state in the work directory, are placed in the clone, in every publish; one that is
       missing, unfinished, made on other tables or holding a cell-night excluded since REFUSES, before the clone, with the
       command that is owed. With --epochs <item> (the chain's serve) the invocation is about that night: one that was not
       added ends no-input, one that the served version shows, its publish finished, is skipped (unit deep_<run>_added_nights).
views, test, carry  as above on the snapshot (no publish marker: nobody reads it yet).
switch (unit deep_<run>_switch)  the snapshot's page index, the seal (every page's queue and view present, the index
       current, THE SERVED-REMOVALS GATE served_removals_approved - lib/serve/served_removals.py: a detection that the
       served version shows and the snapshot does not passes by its cause, a rule of the configuration with its ruling, and is listed
       in SERVED_REMOVALS.csv beside the sealed version; one without such a cause refuses, as does a page row labeled "real" that
       would disappear, until catalog_conform.APPROVED_SERVED_REMOVALS names it with Gregg's ruling; its dry form, removals_describe,
       judges the work directory, its main catalogs and queues derived by the views stage's own code in its read-only mode -
       the clone its source wherever the publish
       did not write, G33: no file the pages read - serve.SERVED_READS: queues, page JSON/CSV, HTML, the merge links,
       never a log - names the work directory and no link resolves into it, the manifest), then under the journal locks
       - the served version's journal directories listed again under them until
       none is new - the lines journalled on the old version since the copy appended to the snapshot's journals
       (journals.append_between), THE LABELS PUT ON THEIR ROWS (below), U switched to it (refused when U names another version
       than the one whose journals were copied) and the lines appended once more; a journal begun on the old version across the
       switch caught up under its own lock. A process killed at any moment loses no label: before the pointer moves the
       snapshot holds every line, and the rest is recorded as OWED before the pointer moves (versions.switch ``owe``) until it
       is done, as is a catch-up that fails (versions.owe_catchup): the next publish or --switch-to completes it first. A refusal before the
       switch discards the snapshot; U unchanged.
       The labels on their rows: a pass gives page rows new names, also names that other rows had, and a page shows what the
       journal says of its row's id. So lines are added to each journal that make every row show what the row of the served
       version with the most of the same detections shows, and no other label (journals.moved_labels, write_moved): a carried
       copy under the row's present id, a carried retraction where an id no longer names that source. No line changes; each
       added one names the id and the line it repeats or ends. A label without a page row stays under its id, or, when that
       names another source's row now, under one that no page row has ("J1200+1000 (no page row, line 12)"); it is reported at
       every pass, and shows again when its source has a row of its own. Of a labeled source that is several rows now the row with
       the most detections shows the label; for a label of real type the report names every other one. A label that lies at the
       position of a row alone never replaces one that the row shows of itself: it is reported. A label "real" whose row has no
       successor refuses, by name, unless the label is approved (APPROVED_SERVED_REMOVALS): asked at the seal (check
       labels_on_their_rows, which also tells the next pass that no label is left to be placed by position) and again under the
       locks, where a label given since the seal's check refuses even so. Every journal of both Stokes is asked before the first
       line is written; one with a line that is not whole refuses, by file and line.
       In the snapshot the views stage also removes the band files its views no longer write (views.deep_stokes_view /
       deep_multi_view prune): a band that vanished is not served from the work directory's earlier view.
start, hub, verify  as above, on U (the new version).
These run together (views, test, start; carry with --carry-from) through U's coalescing slot (lib/serve/coalesce.py):
one publish at a time, a request during one gets one follow-up. The switch prints THE WAY BACK (retired.rollback): `serve
--tier deep --run <label> --switch-to <the version served before>`, then
restore-pages (unit deep_<run>_restore_pages; only when named, alone)  the former registry entries of the retired multiples
       pages and of their main pages, kept in retired_pages.json, registered again in one registration (restore_stage;
       all of them or none): refused while U names a version without the fork's products, and while a publish of U runs.
retire (only when named): the retention of U's versions (sublst_build.retire_stage).
A parity serve is never versioned: it serves its mirror in place. THE DEEP TIER PUBLISHES
ONLY THROUGH VERSIONS: a serve of views, test, carry, page-index, start, hub or verify on a deep run that is not
converted (U not a pointer) and not a parity serve REFUSES (CONVERT_FIRST) - in place it would rewrite the served run
while its pages read it.
THE SWITCH TO AN EARLIER VERSION (--switch-to VERSION, no stage: it runs alone; unit deep_<run>_switch_to; switch_to):
       U switched to a sealed version that was served before - the way back from a publish. It holds U's coalescing slot
       (refused at once while a publish runs), completes an owed catch-up first, and refuses a version that is unknown, not
       sealed, never served or served now, one without a page's queue or catalog view, one whose pages show a row on a cell
       excluded today (G17 on every page: an earlier version was judged by the exclusions of its day), and one that is not
       its manifest in content
       (versions.verify, read before the journal locks are taken: labels are posted meanwhile). Then the switch and the
       catch-up of the labels as in a publish: every label given on the versions served since is in the earlier one
       (which keeps those lines when the switch then refuses: they are labels of the run, and it is not served).
       What it stops serving and serves again is counted and recorded, not gated: taking a publish back is its purpose.
       The carried lines of the later versions stay behind: each row of the earlier version shows what it showed before, but for
       the sources that the reviewer wrote about since; their labels and retractions go to its rows with the most of the same
       detections (journals.returned_labels). A label whose source has no row there is kept, reported, and put on its row by the
       next publish.
       The work directory keeps the newer state, so the next publish serves that again; the registered page entries are not
       changed (_after_switch_to).
       The same command takes the sub-LST cumulative back (serve --tier sublst; unit sublst_<run>_switch_to), under its build
       lock too; there the labels given on the pages of every version served since go to the page rows of the earlier version
       that show their sources, and a real-type one that reaches none, or several, refuses (sublst_build.switch_back).
"""
import contextlib
import copy
import os
import sys
import time

from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.pages import overlay_deep
from exopipe.phase3.lib.serve import (coalesce, common, exclusion_gate, flow, journals, mirror, queues, register, retired,
                                      scripts, servers, versions, views)
from exopipe.phase3.lib.serve import served_removals as SR
from exopipe.phase3.lib.serve.plan import Page, ReviewHook

STAGES = ('convert', 'views', 'test', 'carry', 'page-index', 'start', 'hub', 'verify', 'retire', 'restore-pages')
DEFAULT_OFF = ('convert', 'retire', 'restore-pages')      # run only when named (steps/serve.py select_stages)
PLAN_HOOK = ReviewHook()             # the deep review pages' words (and the restart-only deep pages': plan.FAMILY_MODULES)
PUBLISH = ('views', 'test', 'start')     # a versioned run: on one snapshot, together (carry with them when given)
# the refusal of an in-place write of the deep run that is not converted (deep.run here; the option B all-nights pass,
# lib/catalog/deep_chain.unconverted_refusal)
CONVERT_FIRST = ('convert first: exopipe3 serve --tier deep --run {label} --stages convert; without it the pass '
                 'rewrites the served run in place')


def _S():
    from exopipe.phase3.config import CFG
    return CFG.serve


def _hub_remove(plan):
    """The hub tiers of the retired pages (retired.applies), whose rows leave the hub registry: none while one of the pages is
    still registered (its main page was refused; hub.remove_tiers removes a tier's rows of both Stokes)."""
    if not plan.retired:
        return ()
    d = register.registry_dir(plan)
    if any(register.registered_entry(d, f'p{pg.port}') for pg in plan.retired):
        return ()
    return tuple(sorted({pg.hub[1] for pg in plan.retired if pg.hub}))


def _retired_sources(plan, v, cur):
    """Where each source of the retired pages is in the version ``v`` (retired.placements), for their old links: from the
    newest version ever served that holds their catalogs, the served one ``cur`` first (a publish that switched and never
    registered left them in the version before it); {} when none is kept (the record then keeps its own: register._retire)."""
    if not retired.applies(plan.parity):
        return {}
    olds = [cur] + [x for x in reversed(versions.all_versions(plan.U))
                    if x.vid != v.vid and (cur is None or x.vid != cur.vid) and versions.ever_served(x)]
    old = next((x for x in olds if x is not None and retired.fork_files(x.run)), None)
    if old is None:
        return {}
    return retired.placements(SR.read_state(old.run)['sources'], retired.positions(old.run), SR.read_state(v.run))


def _views_unit(plan):
    return f'deep_{plan.run_name}_views'


def _test_unit(plan):
    return f'deep_{plan.run_name}_test'


def views_stage(run, plan, state, marker=True):
    """The views (module text). ``marker`` False: a snapshot version (the publish) - no publish marker, and the
    views prune the band files they no longer write (views.deep_stokes_view / deep_multi_view prune); in place (a
    parity mirror) the files stay, as production's heredocs leave them."""
    S = _S()
    U = plan.U
    with run.unit(_views_unit(plan), stage='views', tier='deep', run=plan.run_name, parity=plan.parity) as u:
        flow.excl_note(u)
        if plan.parity:
            m = mirror.build(plan.U_src, U)
            u.note(f'parity mirror of {plan.U_src}: copied {", ".join(m["copied"])}; {m["linked"]} entries linked')
        ok, detail = views.deep_merge_current(U)
        u.check('pages_merge_current', ok, detail=detail)
        if not ok:
            u.refuse(f'the review_dir merge of `pages` is absent or stale: {detail} - run `exopipe3 pages --tier deep '
                     f'--stages merge --run {plan.label}` first (decision 6: pages writes the merge, serve reads it)')
        u.note(detail)
        # the publish marker, now that the run is rewritten in place (production's deep publish marker; removed at the run's
        # registration): a page built meanwhile says so. A snapshot version is read by nobody before its switch: no marker
        if marker:
            hp, now = register.set_hold(U, S.PUBLISH_MARKER_TEXT.format(utc=common.utc_text()))
            u.note(f'publish marker {hp} ' + ('written: a page built until the run\'s registration shows its text' if now else
                                              'stands (kept with its own text; removed at the run\'s registration)'))
        singles = [pg.stokes for pg in plan.pages if pg.kind == 'single']
        multis = [pg for pg in plan.pages if pg.kind == 'multi']
        retire = retired.applies(plan.parity)
        if retire and not marker:       # a snapshot version: nothing of the fork is carried over from the work directory
            short = retired.unwritten_chains(U, singles)
            if short:
                u.refuse(f'the multiples chain of the main page of Stokes {", ".join(short)} is still the multiples fork\'s, '
                         f'and --pages leaves that page out: serve both main pages (the fork\'s pages are retired)')
            gone = retired.retire_fork(U)
            u.note(f'multiples pages retired ({", ".join(pg.key for pg in plan.retired)}): '
                   + (f'{len(gone)} products of the fork removed from the version: {", ".join(gone)}' if gone else
                      'the version holds no product of the fork'))
        for ST in ('V', 'I'):
            if ST not in singles:
                continue
            for t in S.DEEP_SINGLES_TIERS:
                K = f'{ST}_{t}'
                pin = f'{U}/source_catalogs/pages_input_{K}.csv'
                if not os.path.exists(queues.tier_queue_path(U, K)):
                    u.note(f'no queue for {K} (tier not built) - skipped as p3s3_serve_tier.sh:17')
                    continue
                u.add_input(pin)
                sec = queues.section_tier_queue(U, K, 'deep')
                u.note(f'{K} multi {sec["multi"]} single {sec["single"]} marginal {sec["marginal"]}')
                u.add_output(queues.tier_queue_path(U, K), 'served_queue')
            res = scripts.run('stokes_queue', [U, ST], log=plan.log_path, unit=u)
            if not res.ok:
                u.refuse(f'p3s3_stokes_queue.py {ST} failed: {res.reason or scripts.last_line(res.tail)}')
            u.add_output(f'{U}/judgements/queue_p3s3_{ST}.txt', 'served_queue')
            v = views.deep_stokes_view(U, ST, review_dir=S.DEEP_VIEW_REVIEW_DIR, prune=not marker)
            u.note(f'{ST} catalog view: {v["rows"]} survivors rows in {v["dir"]}; review_dir re-resolved in the own-Stokes '
                   f'index (D9 residual): {len(v["review_dir_changed"])} rows changed {v["review_dir_changed"][:3]}'
                   + (f'; files no longer written, removed: {", ".join(v["pruned"])}' if v['pruned'] else ''))
            u.meta.setdefault('d9_residual_changed', {})[ST] = v['review_dir_changed']
            u.add_output(v['dir'], 'served_view', tier='deep')
            if retire:
                qpath, chain = retired.chain_queue(U, ST, v['files'], common.queue_ids(f'{U}/judgements/queue_p3s3_{ST}.txt'))
                u.note(f'{ST} multiples chain: {len(chain)} ids in {qpath} (every multiple of the one rule on the page)')
                u.add_output(qpath, 'served_queue')
        for pg in multis:
            ST = pg.stokes
            try:
                qpath, keep, secs = queues.deep_multi_queue(U, ST)
            except Refusal as e:
                state['refused'][pg.key] = str(e)
                u.note(str(e))
                continue
            v = views.deep_multi_view(U, ST, keep, prune=not marker)
            u.note(f'{ST} multiples queue: {sum(len(i) for _, i in secs)} ids ({"; ".join(str(len(i)) for _, i in secs)}); '
                   f'view {v["rows"]} survivors rows in {v["dir"]}'
                   + (f'; files no longer written, removed: {", ".join(v["pruned"])}' if v['pruned'] else ''))
            if not common.has_j_line(qpath):
                state['refused'][pg.key] = f'G1 empty queue: {qpath} - not served'
                continue
            res = scripts.run('multiples_fork', ['served', ST], log=plan.log_path, unit=u, refusal_codes=(1, 2),
                              env={'P3S_LABEL': plan.label, 'FORK_RUN_DIR': U, 'FORK_OUT_DIR': U})
            u.check(f'G4_fork_served_{ST}', res.ok, detail=scripts.last_line(res.tail))
            if not res.ok:
                state['refused'][pg.key] = (f'G4 served-queue content test FAILED - not served '
                                            f'({scripts.last_line(res.tail)})')
                continue
            u.add_output(qpath, 'served_queue')
            u.add_output(v['dir'], 'served_view', tier='deep')
        u.meta['refused_pages'] = dict(state['refused'])      # G17 (exclusions) runs per page in the test stage
    return u


def carry_stage(run, plan, args):
    spec = getattr(args, 'carry_from', None)
    if not spec:
        return None
    with run.unit(f'deep_{plan.run_name}_carry', stage='carry', tier='deep') as u:
        old = journals.resolve_carry_from(plan, spec)
        u.note(f'carry from {old}')
        lines = journals.deep_carry(old, plan.U)
        for l in lines:
            u.note(l)
        n = 0
        for ST in ('V', 'I'):
            j = os.path.join(plan.U, f'judgements_{ST}', 'judgements.jsonl')
            if os.path.exists(j):
                u.add_output(j, 'judgement_journal')
                n += 1
        if not n:
            from exopipe.phase3.core.record import NoInput
            raise NoInput(f'no judgement to carry from {old}')
    return u


def versioned(plan):
    """True when this serve publishes versions of U: U is a pointer (converted) and the serve is not a parity serve."""
    return not plan.parity and versions.is_pointer(plan.U)


def _note(u):
    return f'serve --tier deep {u.name}'


def convert_stage(run, plan):
    """CONVERSION (module text; unit deep_<run>_convert). NoInput when U is versioned already. Returns the unit."""
    from exopipe.phase3.lib.serve import sublst_build as SB
    U = plan.U
    with run.unit(f'deep_{plan.run_name}_convert', stage='convert', tier='deep', run=plan.run_name, parity=plan.parity) as u:
        if plan.parity:
            u.refuse('convert: a parity serve serves its mirror in place - only the served deep run is versioned')
        if versions.is_pointer(U):
            raise NoInput(f'{U} is versioned already (it names version {versions.served(U).vid}; work directory '
                          f'{versions.work_path(U)})')
        if not os.path.isdir(U):
            u.refuse(f'convert: no run directory {U}')
        versions._guard(U, 'the conversion of')
        legacy = os.path.realpath(U)
        state = {'switched': False}
        # the writer lock EXCLUSIVE from before the clone to after the switch: the conversion waits for every writer step of the
        # run (G32 after serve.WRITER_LOCK_WAIT_S), and a writer step that starts meanwhile resolves U after it: the work directory
        with versions.writer_lock(U, what=f'the conversion of {U}'):
            v, info = versions.snapshot(U, legacy, note=_note(u))
            u.meta.update(version=v.vid, clone=info['clone'], source=info['source'], lock_s=info['lock_s'])
            u.note(f'cloned {legacy} as version {v.vid} ({info["clone"]}); its manifest read once: '
                   f'{info["source"]["n_hashed"]} files, {info["source"]["hashed_bytes"]} bytes hashed')
            try:
                flow.build_page_index(u, v.run)
                rec = versions.seal(v, checks=[('page_index_current', SB.index_check)], note=_note(u),
                                    forbid=[versions.work_path(U)], source_strict=True)

                def switch(J):
                    sw = versions.switch(U, v, note=_note(u), record=rec, to_work=True, owe=_owed(plan, J))
                    state['switched'] = True
                    return sw

                def after(sw, J):
                    try:
                        return journals.append_between(sw['converted'], U, J)
                    except Exception as e:
                        raise Refusal(SB._owe(plan, v, None, sw['converted'], False, {}, e, journal_dirs=J)) from e
                sw, J, app = _switch_journalled(U, v, versions.journal_dirs(legacy), lambda: legacy, switch, after)
                W = sw['converted']
                late = _late_journals(plan, v, None, U, [W, legacy], J, sw['owed'])
            except Exception as e:
                if not state['switched'] and os.path.isdir(v.dir):
                    _discard(v, e, _note(u))
                raise
        u.meta.update(work=W, journals=J, caught_up=app, late_journals=late, source_check=rec.get('source_check'))
        u.note(f'CONVERTED: {U} -> version {v.vid} (sealed: {rec["n_files"]} files, {rec["n_bytes"]} bytes; the clone is its '
               f'source: {rec.get("source_check")}); the legacy directory {legacy} is the work directory {W} (every writer '
               f'step writes it); journal lines written on it since the clone, appended: {app}; journals begun on it across '
               f'the switch, caught up: {late}')
        u.add_output(v.path('VERSION.json'), 'run_version', pointer=U)
        _journal_outputs(u, U, sorted(set(J) | set(late)), W)
    return u


def _discard(v, e, note):
    """Discard the never-served version ``v`` after the refusal ``e`` (a failure is added to e's text, never in its place)."""
    try:
        versions.discard(v, note=f'{note}: refused before the switch')
    except Exception as e2:
        versions.add_failure(e, f' - AND version {v.vid} could not be discarded ({e2}): retention retires it')


JOURNAL_ROUNDS = 20      # the switch re-lists the journal directories under their locks until none is new; then it refuses


def _owed(plan, J):
    """versions.switch ``owe``: what the catch-up after a switch of the deep run needs (the journals J, copied by lines)."""
    return {'design_b': False, 'marks': {}, 'journals': list(J), 'note': f'serve --tier {plan.tier} {plan.run_name}'}


def _switch_journalled(U, v, J, src_of, switch, after, early=None):
    """THE SWITCH UNDER THE JOURNAL LOCKS: under the locks of the journal directories J, ``src_of()`` (the run labels are posted
    to now; it may refuse) is listed again; a journal directory begun on it since J was listed (a first label on a page) is
    added and the list taken again under its lock too, until none is new (JOURNAL_ROUNDS, else Refusal). Then, inside the
    same locks, THE CATCH-UP BEFORE THE SWITCH, ``early(src, the run of v, J)`` (default append_between): the lines of J that ``v``
    lacks are appended to it, so that whatever ends this process after the pointer has moved, no label is missing (a failure
    refuses, nothing switched); ``switch(J)``; and ``after(sw, J)``, append_between once more. Returns (sw, J, after's result:
    the lines both appended)."""
    J, pending = sorted(set(J)), []
    for _ in range(JOURNAL_ROUNDS):
        with versions.journal_locks(U, J + pending):
            src = src_of()
            J = sorted(set(J) | set(pending))
            pending = [x for x in versions.journal_dirs(src) if x not in J]
            if pending:
                continue                               # the locks again, with the new journals
            try:
                brought = (early or journals.append_between)(src, v.run, J)
            except Exception as e:
                raise Refusal(f'not switched: the labels of {src} could not be copied into version {v.vid} '
                              f'({type(e).__name__}: {str(e)[:300]}) - {U} unchanged') from e
            sw = switch(J)
            app = after(sw, J)
            return sw, J, {k: brought.get(k, 0) + app.get(k, 0) for k in sorted({**brought, **app})}
    raise Refusal(f'journal directories kept appearing on the served run while {U} was switched ({JOURNAL_ROUNDS} rounds; '
                  f'the last: {pending}) - not switched')


def _late_journals(plan, v, prev, U, olds, J, owed):
    """THE JOURNALS BEGUN ON THE OLD RUN ACROSS THE SWITCH: a journal directory of ``olds`` (the old version's run; for a
    conversion the work directory and the legacy path) not in J - a first label whose POST held that journal's lock, which the
    switch did not hold - is caught up into U under its own lock (the POST is done by then; a later one is answered by a page
    of the new version), until none is new; the catch-up of the switch has then ended: its record ``owed`` is removed
    (versions.settled). A failure is OWED (sublst_build._owe). Returns {journal: lines appended}."""
    from exopipe.phase3.lib.serve import sublst_build as SB
    out = {}
    try:
        for _ in range(JOURNAL_ROUNDS):
            new = [x for x in versions.journal_dirs(*[o for o in olds if os.path.isdir(o)]) if x not in J and x not in out]
            if not new:
                versions.settled(U, owed)
                return out
            with versions.journal_locks(U, new):
                for o in olds:
                    if os.path.isdir(o):
                        for k, n in journals.merge_old_first(o, U, new).items():
                            out[k] = out.get(k, 0) + n
        raise Refusal(f'journal directories kept appearing on {olds[0]} after the switch ({JOURNAL_ROUNDS} rounds)')
    except Exception as e:
        allj = versions.journal_dirs(*[o for o in olds if os.path.isdir(o)])
        raise Refusal(SB._owe(plan, v, prev, olds[0], False, {}, e, journal_dirs=allj)) from e


def snapshot_stage(run, plan, state):
    """The work directory as a new version, seeded with the served journals (module text). state['version'],
    state['seed_version'], state['journals']. Returns the unit."""
    U = plan.U
    with run.unit(f'deep_{plan.run_name}_snapshot', stage='snapshot', tier='deep', run=plan.run_name) as u:
        W = versions.work_path(U)
        if not os.path.isdir(W):
            u.refuse(f'{U} is versioned but has no work directory {W} - not published')
        t0 = time.time()
        with versions.writer_lock(U):              # the added nights' pages are judged and cloned in one state of W
            waited = round(time.time() - t0, 1)
            _, added = overlay_deep.check(W, plan.label)
            v, info = versions.snapshot(U, W, note=_note(u), without=overlay_deep.WORK_ONLY)
        info['lock_wait_s'] += waited
        try:
            placed, words = overlay_deep.apply(v.run, added)
            u.note(f'the nights added to the all-nights pass: {words}')
            if placed:
                u.meta['removed_before'] = before = overlay_deep.held_words(v.run)
                print('\n  '.join([f'serve: {plan.run_name}: {words}'] + before[:10] + (
                    [f'... {len(before)} such detections, all in the record of this unit'] if before[10:] else [])), flush=True)
            u.meta['added_nights'] = placed
            state['added_nights'] = placed
            cur = versions.served(U)
            J = versions.journal_dirs(cur.run, v.run)
            with versions.journal_locks(U, J):
                now = versions.served(U)
                if now is None or now.vid != cur.vid:
                    raise Refusal(f'{U} was switched while its journals were copied ({cur.vid} -> '
                                  f'{now.vid if now else "nothing"}) - not published')
                copied = journals.sublst_copy_journals(cur.run, v.run, journals=J)
        except Exception as e:
            _discard(v, e, _note(u))
            raise
        state.update(version=v, seed_version=cur.vid, journals=J)
        src = info['source']
        u.meta.update(version=v.vid, clone=info['clone'], source=src, lock_s=info['lock_s'], lock_wait_s=info['lock_wait_s'],
                      seeded_from=cur.vid, journals=J, journals_copied=len(copied))
        u.note(f'snapshot of {W} as version {v.vid} ({info["clone"]}); under the writer lock ({info["lock_s"]} s, waited '
               f'{info["lock_wait_s"]} s) its manifest read once: {src["n_hashed"]} files, {src["hashed_bytes"]} bytes hashed '
               f'in {src["hash_s"]} s (walk {src["walk_s"]} s); {len(copied)} journal(s) of the served '
               f'version {cur.vid} copied in under the journal locks')
        u.add_output(v.path('BUILDING.json'), 'run_version_placed')
    return u


def _labels_refused(moved, label, known=None):
    """'', or why the labels ``moved`` (journals.moved_labels) refuse the switch, with the names: a label "real" would show no longer
    (journals.moved_refusals against the approvals of the deep run ``label``)."""
    bad = journals.moved_refusals(moved, SR.approvals(SR.entries(), label), known)
    return bad and (f'{journals.ON_ROWS}: {len(bad)} labels "real" of the served version would show on no page row of the next one, '
                    f'without an approval (catalog_conform.APPROVED_SERVED_REMOVALS): ' + '; '.join(bad))


def _moved_labels(served, new, J, label, known=None):
    """journals.moved_labels of the served run into ``new``; Refusal by _labels_refused."""
    moved = journals.moved_labels(served, new, J)
    why = _labels_refused(moved, label, known)
    if why:
        raise Refusal(why)
    return moved


def switch_stage(run, plan, state):
    """The seal and the switch of the snapshot (module text). Returns the unit."""
    from exopipe.phase3.lib.serve import sublst_build as SB
    v, J = state.get('version'), state.get('journals') or []
    with run.unit(f'deep_{plan.run_name}_switch', stage='switch', tier='deep', version=getattr(v, 'vid', None)) as u:
        if v is None:
            u.refuse('no snapshot version (the snapshot unit did not make one)')
        try:
            flow.build_page_index(u, v.run)                # no publish marker on a version nobody reads yet
            cur = versions.served(plan.U)
            removals = SR.gate(plan.U, cur.run if cur else None, SR.entries(), plan.label)
            asked = {}

            def labels(run_):
                asked.update(_moved_labels(cur.run, run_, J, plan.label) if cur else {})
                return True, '; '.join(journals.moved_text(asked) if cur else ()) or 'every label is under the id of its page row'
            rec = versions.seal(v, required=SB.seal_required(plan, state, v.run),
                                checks=[('page_index_current', SB.index_check), ('served_removals_approved', removals),
                                        (journals.ON_ROWS, labels)],
                                note=_note(u), forbid=[versions.work_path(plan.U)])
            u.note(f'version {v.vid} sealed: {rec["n_files"]} files, {rec["n_bytes"]} bytes (manifest walk {rec["walk_s"]} s; '
                   f'{rec["n_hashed"]} files, {rec["hashed_bytes"]} bytes hashed in {rec["hash_s"]} s); the clone is its '
                   f'source: {rec.get("source_check")}')
            u.note('served removals (served_removals_approved): ' + '\n'.join(removals.lines))
            u.meta['served_removals'] = removals.record
            state['retired_sources'] = _retired_sources(plan, v, cur)

            def served_seed():
                cur = versions.served(plan.U)
                if cur is None or cur.vid != state.get('seed_version'):
                    raise Refusal(f'{plan.U} names {cur.vid if cur else "no version"}, not {state.get("seed_version")} '
                                  f'whose journals the snapshot holds - not switched')
                return cur.run

            def switch(J):
                moved = _moved_labels(cur.run, v.run, J, plan.label, known=asked)      # with every label given until now
                journals.write_moved(v.run, moved)
                for line in journals.moved_text(moved):
                    u.note(line)
                u.meta['labels_on_their_rows'] = {
                    j: [(r['carried_from_source'], r['source_id'], r.get('judge_confidence') or r['carried_as']) for r in rs]
                    for j, rs in moved['copies'].items()}
                sw = versions.switch(plan.U, v, note=_note(u), record=rec, owe=_owed(plan, J))
                state['switched'] = True                   # served now: never discarded, also when the catch-up fails
                return sw

            def after(sw, J):
                try:
                    return SB.catch_up(sw['previous'].run, plan.U, False, {}, journal_dirs=J)
                except Exception as e:
                    raise Refusal(SB._owe(plan, v, sw['previous'], sw['previous'].run, False, {}, e, journal_dirs=J)) from e
            sw, J, app = _switch_journalled(plan.U, v, J, served_seed, switch, after)
            prev = sw['previous']
            late = _late_journals(plan, v, prev, plan.U, [prev.run], J, sw['owed'])
        except Exception as e:
            if not state.get('switched') and v is not None and os.path.isdir(v.dir):
                _discard(v, e, _note(u))
            raise
        state['journals'] = J
        u.meta.update(version=v.vid, previous=prev.vid, caught_up=app, journals=J, late_journals=late,
                      source_check=rec.get('source_check'))
        u.note(f'switched: {plan.U} -> version {v.vid} (previous {prev.vid}); {sw["verify"]}; journal lines written on '
               f'{prev.vid} since the copy, appended: {app}; journals begun on it across the switch, caught up: {late}')
        back = '; then, once this publish has registered its pages: '.join(retired.rollback(plan, prev))
        back = (f'the way back to version {prev.vid}: {back} (possible while retention keeps that version: '
                f'serve.RUN_VERSIONS_KEEP {_S().RUN_VERSIONS_KEEP}; hub rows are not restored)')
        u.note(back)
        print(f'serve: {back}', flush=True)
        u.add_output(v.path('VERSION.json'), 'run_version', pointer=plan.U)
        _journal_outputs(u, plan.U, sorted(set(J) | set(late)), prev.run)
    return u


def _former_pages(plan):
    """(the plan with the pages that restore-pages registers, {page id: former entry}): each retired page recorded in
    retired_pages.json and its main page, with the entries the record keeps (register._retire), in page_entry's form (the
    greenlit layer decides at the registration). Refuses, naming what is missing, when nothing is recorded, an entry is not
    kept, or an entry's queue or catalog directory is not in the version U names."""
    S, d = _S(), register.registry_dir(plan)
    pages = register.retired_entries(d)
    p2 = copy.copy(plan)
    p2.retired, p2.all_pages = [], [Page(p2, k, c) for (t, k), c in S.PAGES.items() if t == plan.tier]
    by = {pg.key: pg for pg in p2.all_pages}
    entries, bad = {}, []
    for old, succ in S.DEEP_RETIRED_PAGES.items():
        r = pages.get(f'p{by[old].port}')
        if r is None:
            continue
        for key, e in ((old, r.get('entry')), (succ, r.get('successor_entry'))):
            pid = f'p{by[key].port}'
            if not (isinstance(e, dict) and e.get('id') == pid and isinstance(e.get('argv'), list)):
                bad.append(f'the record of p{by[old].port} keeps no former entry of {pid}')
                continue
            a = e['argv']
            at = {k: v for k, v in zip(a, a[1:]) if k in ('--run', '--queue', '--catalog-dir', '--mchain-queue',
                                                         '--mchain-catalog-dir')}
            if os.path.normpath(at.get('--run', '')) != os.path.normpath(plan.U):
                bad.append(f'the former entry of {pid} serves {at.get("--run")}, not {plan.U}')
            gone = [v for v in at.values() if not os.path.exists(v)]
            if gone:
                bad.append(f'the former entry of {pid} reads {", ".join(gone)}, which the run does not hold')
            entries[pid] = dict(e, greenlit=False, inspection_title=None)
    if not entries and not bad:
        raise Refusal(f'restore-pages: {register.retired_file(d)} records no retired page of the deep tier - nothing to restore')
    if bad:
        raise Refusal(f'restore-pages: {"; ".join(bad)} - nothing registered. The former pages need the version they were '
                      f'served from: `exopipe3 serve --tier deep --run {plan.label} --switch-to <version id>` first (the publish '
                      f'that retired them printed the id)')
    p2.pages = [pg for pg in p2.all_pages if f'p{pg.port}' in entries]
    return p2, entries


def restore_stage(run, plan):
    """THE WAY BACK, its second step (lib/serve/retired.py): the retired pages and their main pages registered with their
    former entries (_former_pages) in ONE registration - each past the exclusion gate and the App probe first, as at a
    publish; one that fails refuses them all (a main page of the former catalogs without its multiples page, or the reverse,
    is neither state). A later publish retires the pages again."""
    if plan.parity:
        raise Refusal('restore-pages: a parity serve retires no page')
    b = coalesce.slot_for(plan.U).builder()
    if b:
        raise Refusal(f'restore-pages: a publish of {plan.U} runs (pid {b.get("pid")} on {b.get("host")}, since {b.get("utc")}) '
                      f'- after it ends; nothing registered')
    p2, entries = _former_pages(plan)
    U = plan.U

    def prepare(u):
        items = []
        for pg in p2.pages:
            if exclusion_gate.refuses('deep', plan.family):
                scan = exclusion_gate.scan_server_page(pg, U)
                if scan.hits:
                    u.refuse(f'restore-pages: G17 serve-time exclusion gate, page {pg.key}: {scan.summary()} - nothing registered')
            exp = servers.app_probe(plan, pg, U, unit=u)
            if exp.get('n_unexplained'):               # it was served so: said, not refused
                u.note(f'page {pg.key}: {exp["n_unexplained"]} queue ids its server does not show, e.g. {exp["unexplained"][:3]}')
            items.append((pg, U, entries[f'p{pg.port}'], exp, [x for x in (pg.at('queue', U), pg.at('mchain_queue', U)) if x]))
        u.note(f'the former entries of {", ".join(entries)} ({register.retired_file(register.registry_dir(plan))})')
        return items, {}
    return flow.register_pages(run, p2, prepare, f'deep_{plan.run_name}_restore_pages', stage='restore-pages', holds='refuse')


def _journal_outputs(u, U, J, old, back=False):
    """Each journal of U after the catch-up: class judgement_journal, starting with every line of the old run's (its seed
    copy, then the lines appended on it since, in order); with ``back`` (the way back, returned_labels) holding every line that the
    reviewer's acts wrote there."""
    for jd in J:
        j, ref = os.path.join(U, jd, 'judgements.jsonl'), os.path.join(old, jd, 'judgements.jsonl')
        if os.path.exists(j):
            u.add_output(j, 'judgement_journal', **{'labels_of' if back else 'carried_from': ref if os.path.exists(ref) else None})


# ---- the switch to an earlier version (--switch-to) ------------------------------------------------------------------
def _version_named(plan, vid):
    """(the version ``vid`` of the run, the version it serves now). Refusal for a parity serve, a run that is not
    versioned and an unknown version (the run's versions named)."""
    U = plan.U
    if plan.parity:
        raise Refusal('--switch-to: a parity serve serves its mirror in place - only the served run has versions')
    cur = versions.served(U)
    if cur is None:
        raise Refusal(f'--switch-to {vid}: {U} is not a versioned run, it has no earlier version'
                      + (' - ' + CONVERT_FIRST.format(label=plan.label or '<label>') if plan.tier == 'deep' else ''))
    have = versions.all_versions(U)
    v = next((x for x in have if x.vid == vid), None)
    if v is None:
        raise Refusal(f'--switch-to {vid}: no version of {U}; its versions: {", ".join(x.vid for x in have)} '
                      f'({cur.vid} is served)')
    return v, cur


def _switch_to_refusals(plan, v, cur):
    """Why ``v`` may not be served again ([] when it may): what the module text names, except its content
    (versions.verify, the slow test). Read-only. Returns (reasons, lines)."""
    if v.vid == cur.vid:
        return [f'{plan.U} serves version {v.vid} already'], []
    if v.record() is None:
        return [f'version {v.vid} is not sealed (no completion record: a build that did not finish)'], []
    if not versions.ever_served(v):
        return [f'version {v.vid} was never served: a new state is served by a publish and its gates, never by '
                f'--switch-to'], []
    why, lines = [], []
    for pg in plan.pages:
        lacks = [os.path.relpath(p, v.run) for p in (pg.at('queue', v.run), pg.at('catalog', v.run))
                 if p and not os.path.exists(p)]
        if lacks:                                          # what the seal of a publish requires (sublst_build.seal_required)
            why.append(f'version {v.vid} holds no {" and no ".join(lacks)}: page {pg.key} cannot be built on it')
        scan = exclusion_gate.scan_server_page(pg, v.run, strict=True, tier=plan.tier)
        lines.append(f'G17 serve-time exclusion gate, page {pg.key} of version {v.vid}: {scan.summary()}')
        if scan.hits:
            why.append(f'G17 serve-time exclusion gate: page {pg.key} of version {v.vid} shows rows on cells excluded '
                       f'today ({scan.summary()}) - an excluded cell is never served again; publish a new version instead')
    return why, lines


def _differences(cur, v):
    """(line, record): what the served version ``cur`` serves and ``v`` does not, and the reverse, in catalog rows, sources
    and queue entries (served_removals.compare, both ways). A report: what cannot be compared is named and stops nothing
    (the version left may be the broken one)."""
    try:
        a, b = SR.read_state(cur.run), SR.read_state(v.run)
        ways = (('no_longer_served', SR.compare(a, b)), ('served_again', SR.compare(b, a)))
    except Exception as e:                              # noqa: BLE001 - reported, see above
        return f'what the two versions serve could not be compared ({type(e).__name__}: {e})', None

    def text(c):
        return (f'{len(c["rows"])} catalog rows, {len(c["sources"])} of {c["n_sources"]} sources and {len(c["queues"])} of '
                f'{c["n_queued"]} queue entries')
    rec = {k: {'rows': len(c['rows']), 'sources': [s['key'] for s in c['sources']],
               'queues': [f'{q["queue"]} {q["key"]}' for q in c['queues']]} for k, c in ways}
    lacks = [(x.vid, ', '.join(n for n in SR.ROW_FILES + SR.REQUIRED_DIRS if not os.path.exists(os.path.join(x.run, n))))
             for x in (cur, v)]
    return (f'served by {cur.vid} and not by {v.vid}: {text(ways[0][1])}; served by {v.vid} and not by {cur.vid}: '
            f'{text(ways[1][1])}' + ''.join(f'; version {vid} holds no {n} - nothing of it is counted' for vid, n in lacks
                                            if n)), rec


def _after_switch_to(plan, v):
    """What the switch to the earlier version ``v`` does not do (printed and recorded)."""
    if plan.tier == 'sublst':
        return [f'the LST runs keep the newer state: the next cumulative build serves it again, compared with version {v.vid} - '
                f'run none while version {v.vid} is to stay',
                'the registered page entries are as they were']
    label = plan.label or '<label>'
    return [f'the work directory {versions.work_path(plan.U)} keeps the newer state: the next publish (serve --tier deep, '
            f'the per-hour chain\'s included) serves it again - keep the deep publishes stopped while version {v.vid} is to '
            f'stay. That publish is compared with version {v.vid}',
            'the registered page entries are as they were: registering former entries, where the publish taken back '
            'changed them, is a separate step after this one '
            + (f'(exopipe3 serve --tier deep --run {label} --stages restore-pages)' if 'restore-pages' in STAGES else
               '(this code has no stage for it)')]


def describe_switch_to(plan, vid):
    """The dry form of switch_to (read-only): its lines."""
    try:
        v, cur = _version_named(plan, vid)
        why, lines = _switch_to_refusals(plan, v, cur)
        owed = versions.owed_catchup(plan.U)
    except Refusal as e:
        return [f'  WOULD REFUSE: {e}']
    out = [f'  {x}' for x in lines + ([_differences(cur, v)[0]] if not why else [])]
    if owed:
        out.append(f'  first the owed journal catch-up of version {owed.get("from_version")} into '
                   f'{owed.get("to_version")}')
    if why:
        return out + [f'  WOULD REFUSE: {w}' for w in why]
    return out + [f'  would switch {plan.U} from version {cur.vid} back to {v.vid}, once its content is re-read against its '
                  f'manifest (not done here) and with the labels posted on {cur.vid} carried over'] + \
        [f'  then: {x}' for x in _after_switch_to(plan, v)]


def switch_to(run, plan, vid):
    """THE SWITCH TO AN EARLIER VERSION (module text). A Refusal when the request itself is wrong or a publish holds the
    slot; the unit <tier>_<run>_switch_to is refused for everything else. A refusal before the switch changes nothing."""
    from exopipe.phase3.lib.serve import coalesce
    from exopipe.phase3.lib.serve import sublst_build as SB
    U = plan.U
    _version_named(plan, vid)
    versions._guard(U, 'the switch to an earlier version of')
    slot = coalesce.slot_for(U)
    # held, never submitted: a request left to another builder would run a publish in the place of this switch
    with slot.held(f'serve --tier {plan.tier} --switch-to {vid} {run.run_id}') as mine:
        if not mine:
            b = slot.builder() or {}
            raise Refusal(f'--switch-to {vid}: a publish of {U} runs (pid {b.get("pid")} on {b.get("host")}, since '
                          f'{b.get("utc")}; slot {slot.d}) - nothing done; run this again when it has ended')
        with SB.build_lock(plan) if plan.tier == 'sublst' else contextlib.nullcontext():
            if flow.halts(SB.catchup_stage(run, plan), 'catch-up', need_done=True):
                return
            _switch_to_unit(run, plan, vid)
    if slot.pending():
        print(f'serve: a publish of {U} was requested while the switch to {vid} ran (slot {slot.d}): the next serve of the run '
              f'builds it and serves the newer state again', file=sys.stderr)


def _switch_to_unit(run, plan, vid):
    from exopipe.phase3.lib.serve import sublst_build as SB
    U = plan.U
    with run.unit(f'{plan.tier}_{plan.run_name}_switch_to', stage='switch-to', tier=plan.tier, version=vid) as u:
        v, cur = _version_named(plan, vid)
        why, lines = _switch_to_refusals(plan, v, cur)
        for x in lines:
            u.note(x)
        if why:
            u.refuse('; '.join(why))
        line, diff = _differences(cur, v)
        u.note(line)
        u.meta['differences'] = diff
        flow.build_page_index(u, v.run)                    # kept when current; its files are not the manifest's
        ok, detail = versions.verify(v)                    # the whole content test, before the journal locks
        u.check('version_content', ok, detail=detail)
        if not ok:
            u.refuse(f'not switched: {detail}')
        rec = v.record()

        def served_now():
            now = versions.served(U)
            if now is None or now.vid != cur.vid:
                raise Refusal(f'{U} names {now.vid if now else "no version"}, not {cur.vid} as when this began - not '
                              f'switched')
            return now.run

        def switch(J):                                     # verified above: its record stands for that reading
            return versions.switch(U, v, note=_note(u), record=rec, owe=_owed(plan, J))

        def after(sw, J):
            try:
                return SB.catch_up(cur.run, U, False, {}, journal_dirs=J)
            except Exception as e:
                raise Refusal(SB._owe(plan, v, cur, cur.run, False, {}, e, journal_dirs=J)) from e
        if plan.tier == 'sublst':
            J, app, u.meta['labels_placed'] = SB.switch_back(plan, v, served_now, note=_note(u), record=rec)
            late = {}
            for vid_, by in u.meta['labels_placed'].items():
                for s0, x in ((s0, x) for ids in by.values() for s0, x in sorted(ids.items())):
                    far, by = x.get('apart'), (x.get('apart') or {}).get('detections')
                    u.note(f'the label {s0} ({x["label"]}) given on version {vid_}: ' + (
                        f'on the page row {x["rows"][0]} of version {v.vid}, {far["arcmin"]} arcmin from the labeled page: the '
                        f'label at RA, Dec {far["label_at"]} deg, the row at {far["row_at"]} deg, found by '
                        + (f'{len(by)} shared detection(s): {", ".join(by[:3])}' if by else 'position') if far else
                        f'not on the page row {x["rows"][0]} of version {v.vid}, which keeps the label of another page'
                        if len(x['rows']) == 1 and x['lines'] else
                        f'on the page row {x["rows"][0]} of version {v.vid}, which shows its source' if len(x['rows']) == 1 else
                        f'on no page of version {v.vid} ({len(x["rows"])} page rows could be its source: {x["rows"]}), kept '
                        + ('in this record only: its id names another source there' if x['lines'] else 'in its journal')))
        else:
            def early(src, run_, J):
                since = [w.run for w, _utc in versions.served_since(U, v)] if journals.lacking(src, run_, J) else []
                moved = journals.returned_labels(run_, since, J)
                journals.write_moved(run_, moved)
                for x in journals.moved_text(moved, back=True):
                    u.note(x)
                return {j: len(xs) for j, xs in moved['given'].items()}
            sw, J, app = _switch_journalled(U, v, versions.journal_dirs(cur.run, v.run), served_now, switch, after, early)
            late = _late_journals(plan, v, cur, U, [cur.run], J, sw['owed'])
        u.meta.update(version=v.vid, previous=cur.vid, caught_up=app, journals=J, late_journals=late)
        u.note(f'switched back: {U} -> version {v.vid} (previous {cur.vid}); {detail}; journal lines of {cur.vid} it lacked, '
               f'appended: {app}; journals begun on {cur.vid} across the switch, caught up: {late}')
        for x in _after_switch_to(plan, v):
            u.note(x)
            print(f'serve: {x}', flush=True)
        u.add_output(v.path('VERSION.json'), 'run_version', pointer=U)
        _journal_outputs(u, U, sorted(set(J) | set(late)), cur.run if plan.tier == 'deep' else '', back=True)
    return u


def _on(plan, v):
    """The plan with U the snapshot's run (its views, test and carry write there; its log is the version's)."""
    vp = copy.copy(plan)
    vp.U = v.run
    vp.log_path = os.path.join(v.run, 'incremental.log')
    return vp


def publish(args, run, plan, stages):
    """A VERSIONED PUBLISH (module text): snapshot, views, test, [carry], switch on the snapshot, then start, hub, verify on U.
    A refusal before the switch discards the snapshot."""
    from exopipe.phase3.lib.serve import sublst_build as SB
    state = flow.new_state()
    if flow.halts(SB.catchup_stage(run, plan), 'catch-up', need_done=True):
        return
    if flow.halts(snapshot_stage(run, plan, state), 'snapshot', need_done=True):
        return
    v, vp = state['version'], _on(plan, state['version'])
    try:
        if flow.halts(views_stage(run, vp, state, marker=False), 'views'):
            return
        if flow.halts(flow.test_stage(run, vp, state, _test_unit(plan), root=v.run), 'test'):
            return
        if 'carry' in stages and flow.halts(carry_stage(run, vp, args), 'carry'):
            return
        if flow.halts(switch_stage(run, plan, state), 'switch', need_done=True):
            return
    finally:
        if not state.get('switched') and os.path.isdir(v.dir):
            try:
                versions.discard(v, note=f'serve --tier deep {plan.run_name}: a stage refused before the switch')
            except Exception as e:                      # retention retires an unserved version whose builder is gone
                print(f'serve: version {v.vid} not discarded ({e})', file=sys.stderr)
    flow.start_stage(run, plan, state)                 # U's page index: the version's (current, kept)
    if 'hub' in stages and not getattr(args, 'no_hub', False):
        flow.hub_stage(run, plan, state, remove=_hub_remove(plan))
    if 'verify' in stages:
        flow.verify_stage(run, plan)
    if state.get('added_nights') and {'hub', 'verify'} <= set(stages) and not getattr(args, 'no_hub', False) \
            and not [u for u in run.units if u.status in ('refused', 'error')]:
        with run.unit(_added_unit(plan), stage='added-nights', tier='deep', version=v.vid) as u:
            u.meta['added_nights'] = state['added_nights']
            u.note(f'version {v.vid} shows the added nights and its pages are registered: '
                   + ', '.join(f'{x["lst"]}_{x["night"]}' for x in state['added_nights']['nights']))
            u.add_output(os.path.join(v.run, overlay_deep.APPLIED), 'deep_added_nights', test=False)


def _added_unit(plan):
    return f'deep_{plan.run_name}_added_nights'


def added_night(run, plan, args):
    """serve --epochs <item> (the per-hour chain; `newest`: whatever the added nights' pages hold now): True when a publish is
    owed for it. False when the served version shows this state of the added nights and its publish finished (unit skipped-valid),
    or when there is nothing to show (unit no-input, in words). Refusal when the night was added and its pages are not made."""
    from exopipe.phase3.core import cells, record
    want = None
    if args.epochs.strip() != overlay_deep.NEWEST:
        items = cells.expand_epochs(args.epochs)
        if len(items) != 1:
            raise Refusal(f'serve --tier deep --epochs takes ONE item <LST>_<YYYY-MM-DD> (got {len(items)})')
        want = cells.parse_epoch(items[0])
    W = versions.work_path(plan.U)
    with versions.writer_lock(plan.U, f'the added nights of {plan.U}'):
        with run.unit(f'deep_{plan.run_name}_added_night_wanted', stage='added-nights', tier='deep', epochs=args.epochs) as u:
            O, r = overlay_deep.check(W, plan.label)
            if not O:
                raise NoInput(f'{args.epochs}: {r}')
            if want and want not in [(x['lst'], x['night']) for x in r['nights']]:
                if overlay_deep.registered(W, plan.label, want):
                    u.refuse(f'{args.epochs} was added to the all-nights pass and its pages are not made: '
                             f'{overlay_deep.owed_text(plan.label, args.epochs)}')
                raise NoInput(f'{args.epochs} was not added to the all-nights pass: nothing of it is to be served')
            cur = versions.served(plan.U)
            if overlay_deep.standing_on(cur and cur.run, plan.label) != r['tie']:
                u.refuse(f'the served version {cur and cur.vid} of {plan.U} was not made from the all-nights pass the nights were '
                         f'added to: that pass is switched first, with its own checks - `exopipe3 serve --tier deep --run '
                         f'{plan.label}`')
            u.note(overlay_deep.words(r))
            u.add_output(os.path.join(O, overlay_deep.RECORD), 'deep_overlay_record', test=False)
    if u.status != 'done':
        if u.status == 'no-input':
            print(f'serve: {plan.run_name}: no input: {u.reason}', flush=True)
        return False
    cur, rec = versions.served(plan.U), record.load_record(run.out_root, 'serve', _added_unit(plan)) or {}
    m = rec.get('meta') or {}
    if cur and rec.get('status') == 'done' and m.get('version') == cur.vid \
            and (m.get('added_nights') or {}).get('digest') == r['digest'] == overlay_deep.applied(cur.run).get('digest'):
        from exopipe.phase3.lib.pages.common import mark_skipped
        mark_skipped(run, f'deep_{plan.run_name}_snapshot', f'version {cur.vid} shows {overlay_deep.words(r)}; its pages are registered')
        return False
    return True


def run(args, run, plan, stages):
    """restore-pages (named, alone); or convert (when named), then a versioned publish (versioned(plan) and any of views, test,
    carry, start) or the stages in place (a legacy or parity run; page-index, hub, verify alone), then retire (when named)."""
    if 'restore-pages' in stages:
        if len(stages) > 1:
            raise Refusal(f'restore-pages runs alone (named with {", ".join(s for s in stages if s != "restore-pages")}); '
                          f'nothing done')
        restore_stage(run, plan)
        return
    rest = [s for s in stages if s not in DEFAULT_OFF]
    if 'convert' in stages:
        from exopipe.phase3.lib.serve import sublst_build as SB
        if flow.halts(SB.catchup_stage(run, plan), 'catch-up', need_done=True):      # a conversion killed after its switch
            return
        if flow.halts(convert_stage(run, plan), 'convert'):
            return
    if versioned(plan) and set(rest) & {'views', 'test', 'carry', 'start'}:
        missing = [s for s in PUBLISH if s not in rest]
        if missing:
            raise Refusal(f'{plan.U} is a versioned run: views, test and start publish one snapshot together (carry with them) '
                          f'- {", ".join(missing)} not selected; nothing done')
        from exopipe.phase3.lib.serve import sublst_build as SB
        if getattr(args, 'epochs', None) and not added_night(run, plan, args):
            return
        SB.coalesced(args, run, plan, rest, publish)
    elif rest:
        if not plan.parity and not versions.is_pointer(plan.U):
            raise Refusal(f'{plan.U} is not a versioned run: the deep tier publishes only through versions - '
                          + CONVERT_FIRST.format(label=plan.label or '<label>') + '; nothing done')
        in_place(args, run, plan, rest)
    if 'retire' in stages:
        from exopipe.phase3.lib.serve import sublst_build as SB
        flow.halts(SB.retire_stage(run, plan, args), 'retire')


def in_place(args, run, plan, stages):
    """The stages on U in place: a parity mirror; page-index, hub, verify of a versioned run (production's in-place deep
    serve of an unconverted run refuses in run: CONVERT_FIRST)."""
    state = flow.new_state()
    # a refused views / test / carry stage stops the later stages (flow.halts): no server is replaced after a refusal
    if 'views' in stages:
        if flow.halts(views_stage(run, plan, state), 'views'):
            return
    elif any(s in stages for s in ('test', 'start')):
        rec = flow.require_done(run, _views_unit(plan), 'the deep views')
        state['refused'].update((rec.get('meta') or {}).get('refused_pages') or {})
    if 'test' in stages:
        if flow.halts(flow.test_stage(run, plan, state, _test_unit(plan)), 'test'):
            return
    elif 'start' in stages:
        exp, refused = flow.expected_from_record(run, _test_unit(plan), 'start')
        state['expected'].update(exp)
        state['refused'].update(refused)
    if 'carry' in stages:
        if flow.halts(carry_stage(run, plan, args), 'carry'):
            return
    if 'start' in stages:
        flow.start_stage(run, plan, state)                 # builds the page index before the registration
    elif 'page-index' in stages:
        if flow.halts(flow.page_index_stage(run, plan, 'deep'), 'page-index'):
            return
    if 'hub' in stages and not getattr(args, 'no_hub', False):
        flow.hub_stage(run, plan, state, remove=_hub_remove(plan))
    if 'verify' in stages:
        flow.verify_stage(run, plan)


def removals_describe(U, label):
    """THE GATE'S DRY FORM (read-only): the work directory of U - what the next publish would snapshot, its main catalogs and queues
    derived by the views stage's own code in its read-only mode (served_removals.derived_views) - judged against the version U serves,
    with the approvals of the deep run ``label``."""
    cur, W = versions.served(U), versions.work_path(U)
    try:
        approved, st = SR.approvals(SR.entries(), label), SR.served_state(U, cur.run if cur else None)
        if st is None:
            return [f'  served removals: not compared ({U} does not exist: a first publish)']
        if not os.path.isdir(W):
            return [f'  served removals: not compared (no work directory {W})']
        with overlay_deep.composed(W, label) as D:
            lines = SR.dry_form(SR.deep_judge(st, SR.read_state(D, derive=True), D, approved), (), cur.run)
    except Refusal as e:
        return [f'  served removals: WOULD REFUSE THE SWITCH - {e}']
    return [f'  {x}' for x in lines]


def labels_describe(U, label):
    """The dry form of the labels put on their rows (read only): the names that would refuse, and moved_text of the labels of the version U
    serves against the catalogs of the work directory that the publish's views are made of."""
    cur, W = versions.served(U), versions.work_path(U)
    if cur is None or not os.path.isdir(W):
        return []
    try:
        with overlay_deep.composed(W, label) as D:
            moved = journals.moved_labels(cur.run, D, versions.journal_dirs(cur.run), at=cur.run, catalogs=lambda run, S: [
                os.path.join(run, f'source_catalogs_{S}_{t}') for t in _S().DEEP_SINGLES_TIERS])
        why = _labels_refused(moved, label)
    except Refusal as e:
        return [f'  labels on their rows: WOULD REFUSE THE SWITCH - {e}']
    return [f'  labels on their rows: WOULD REFUSE THE SWITCH - {why}'] * bool(why) + [f'  {x}' for x in journals.moved_text(moved)]


def describe(plan, stages, args):
    """Dry-run plan of the deep tier (read-only)."""
    U = plan.U_src
    ok, detail = views.deep_merge_current(U) if os.path.isdir(U) else (False, f'{U} absent')
    print(f'  pages merge (written by `pages`): {"current" if ok else "WOULD REFUSE"} - {detail}')
    import csv
    import glob
    nost = []
    for p in sorted(glob.glob(f'{U}/source_catalogs/*_sources_survivors.csv')):
        with open(p) as f:
            if 'stokes' not in (csv.DictReader(f).fieldnames or []):
                nost.append(os.path.basename(p))
    print('  G2 union with a stokes column: ' + ('ok' if not nost else f'WOULD REFUSE - {len(nost)} union files carry no '
                                                  f'stokes column (built before the D9 fix 09995b5), e.g. {nost[0]}'))
    refuses = exclusion_gate.refuses('deep')
    for pg in plan.pages:
        if pg.family != 'review':
            continue
        scan = exclusion_gate.scan_server_page(pg, U, strict=False)
        print(f'  G17 serve-time exclusion gate, page {pg.key} ({"refusing" if refuses else "report only"}; the rows its '
              f'server reads): {scan.summary()}' + (' - WOULD NOT BE SERVED' if scan.hits and refuses else ''))
    for ST in ('V', 'I'):
        for t in _S().DEEP_SINGLES_TIERS:
            q = queues.tier_queue_path(U, f'{ST}_{t}')
            print(f'  tier queue {ST}_{t}: ' + (f'{len(common.queue_ids(q))} ids' if os.path.exists(q) else 'absent'))
        if retired.applies(plan.parity):
            continue
        fr = queues.fork_raw_queues(U, ST)
        print(f'  fork raw queues {ST}: ' + (', '.join(os.path.basename(p) for _, p in fr) if fr else
                                             'NONE - the multiples page would refuse (G3)'))
    if plan.retired and 'restore-pages' not in stages:
        print(f'  multiples pages retired (Gregg 2026-10-27, lib/serve/retired.py): '
              + ', '.join(f'p{pg.port} -> p{next(p.port for p in plan.all_pages if p.key == _S().DEEP_RETIRED_PAGES[pg.key])}'
                          for pg in plan.retired)
              + ' leave the registry and the hub at the registration; the main pages take their multiples chain from the one '
                'rule; nothing of the fork is in the new version, so a source that only the former multiples chain shows leaves '
                'the main pages too (named by the served-removals gate)')
        W = versions.work_path(plan.U) if versioned(plan) else U
        short = retired.unwritten_chains(W, [pg.stokes for pg in plan.pages if pg.kind == 'single'])
        if short and 'views' in stages:
            print(f'  WOULD REFUSE: the main page of Stokes {", ".join(short)} still has the fork\'s chain, and --pages leaves '
                  f'it out: serve both main pages')
    if 'restore-pages' in stages:
        if len(stages) > 1:
            print('  WOULD REFUSE: restore-pages runs alone')
        try:
            _, entries = _former_pages(plan)
            print(f'  restore-pages: the former entries of {", ".join(entries)} would be registered')
        except Refusal as e:
            print(f'  WOULD REFUSE: {e}')
        return
    if getattr(args, 'carry_from', None):
        print(f'  carry from: {getattr(args, "carry_from")}')
    if not plan.parity:
        for line in versions.describe(plan.U):
            print(line)
        if not versioned(plan) and 'convert' not in stages and [s for s in stages if s not in DEFAULT_OFF]:
            print(f'  WOULD REFUSE: {plan.U} is not a versioned run - '
                  + CONVERT_FIRST.format(label=plan.label or '<label>'))
        if 'convert' in stages:
            print(f'  convert: the run cloned as a version, sealed, U switched to it; the legacy directory becomes the work '
                  f'directory {versions.work_path(plan.U)}')
        elif versioned(plan) and set(stages) & set(PUBLISH):
            print(f'  versioned publish: snapshot of {versions.work_path(plan.U)}, views/test/[carry] on it, seal, switch of '
                  f'{plan.U}, then the registration')
        if versioned(plan):
            for line in overlay_deep.describe_publish(versions.work_path(plan.U), plan.label):
                print(line)
            for line in removals_describe(plan.U, plan.label) + labels_describe(plan.U, plan.label):
                print(line)
    if os.path.isdir(plan.U or '') and ('start' in stages or 'page-index' in stages):
        print(flow.page_index_describe(plan.U))
