"""exopipe3 notify - the ONE email of an LST hour of a night, sent at the end of Phase 3.

Gregg 2026-11-12: "one email at the end of Phase 3 that is close to identical to the current one in what is included, just
with the transient and forced photometry highlights added." The email is Phase 2's report (thermal noise, ionosphere
quality, Phase 2's transient summary, the same attachments in the same order: phase2_science_agg.send_email_report), then
the wideband step's report when that step deferred it (post_process_science --defer_email: its body as its own section,
last, and its attachments after Phase 2's; lib/notify/wideband.py), with one block placed above its sections, the Phase 3
highlights of the hour:
  1. the state of the hour's Phase 3 chain, and every limit or missing input;
  2. every DETECTION of a target of the Hot / Warm Jupiter and 10 pc samples, in forced photometry or as an untargeted
     candidate associated with the target (association through core/astrometry: offset percentile and chance-coincidence
     probability, no radius);
  3. the most significant transient candidates of the hour that pass every default filter of their served page: Stokes V
     first, then Stokes I (notify.TOP_N of each, default 10).
Below Phase 2's thermal noise and ionosphere sections stands the ionosphere's diffractive scale from the hour's peel solutions,
or the reason there is none (lib/notify/peelqa.py; measured by the closing step before this one, `exopipe3 peelqa`).
Nothing is computed: the block is read from the tables the hour's searches, catalogs, forced photometry and pages wrote.

    exopipe3 notify --epochs 04h_2025-10-14                               # the closing step of the per-hour chain: sends when
                                                                          # notify.SEND is True, else writes <out>/notify/<item>.eml
    exopipe3 notify --epochs 04h_2025-10-14 --write-to /fast/gh/tmp/mail  # review copy: nothing is sent or posted
    exopipe3 notify --epochs 04h_2025-10-14 --chain-record <jobs>/<job>/items/04h_2025-10-14.json
    exopipe3 notify --epochs 04h_2026-12-31 --before-phase3               # an hour that waits for its LST's new co-adds
                                                                          # (core/new_coadds.py): Phase 2's report, before its Phase 3

--before-phase3: Phase 2's report as it is without Phase 3 (its transient detections, no highlights), with a sentence that Phase 3 has
not run, the peel measurement and the wideband step's report. It is sent when notify.SEND_BEFORE_PHASE3 and notify.SEND are True, else
written to <out>/notify/<item>_before_phase3.eml and .html. The email at the end of Phase 3 comes as for every hour.

Unit of work: one hour (item <LST>_<date>); record <out>/_records/notify/<item>.json.
Inputs:  the hour's Phase 2 run directory (core/inputs.latest_science_dir: QA/, Dewarp_Diagnostics/, detections/, the
         detection tables, QA/email_deferred.json when Phase 2 ran with --defer_email); the wideband step's deferred report
         <paths.PHASE1_ROOT>/<LST>/<date>/<Phase 1 run Phase 2 read>/QA/wideband_email_deferred.json (its absence is a
         limit the block states); the tables named in config section
         `notify` (one reader per tier in lib/notify/sources.py); the chain's item record (--chain-record; runner.CHAIN_FINALLY).
Outputs: the email (and the Slack post of the Phase 2 mailer, when a webhook is configured), or with --write-to the files
         <prefix>_<item>.eml and <prefix>_<item>.html; <out>/notify/<item>_highlights.html (the block alone, always).
Failure modes (exit 2 = refused; 3 = no input; 1 = error):
  N1  the hour has no Phase 2 run directory: no report can be built (exit 3; nothing is sent).
  N2  a table a tier's reader needs is missing or lacks a column: NOT a refusal - the block says which tier is missing
      and why, and the email is sent (a failed or refused hour is reported, never silent).
  N3  the mailer raises: exit 1 (the block is kept under <out>/notify/).
Per hour: the last closing step of the 'epoch' chain (runner.CHAIN_FINALLY): it runs whatever the chain's outcome. Phase 2 runs
with --defer_email in that mode, so the hour sends one email, not two.
"""
import os
import sys

SUMMARY = "the hour's one email: the Phase 2 report plus the Phase 3 highlights (target detections, top transients)"
TIERS = ()
SELECTORS = ('epochs',)
CONFIG = ('notify', 'paths', 'runner', 'peelqa')
WRITES = True
PRODUCTS = False   # writes no data product (no GITTAG to stamp): cli.main skips the code-identity check
SPACE_GATE = False  # no space gate (cli.space_gate_of): a notice is kilobytes, and an alert must go out when room is low


def add_arguments(p):
    g = p.add_argument_group('notify')
    g.add_argument('--chain-record', metavar='FILE', help="the per-hour chain's item record (runner.CHAIN_FINALLY passes it)")
    g.add_argument('--before-phase3', action='store_true', help="Phase 2's report of an hour whose Phase 3 waits (module docstring)")
    g.add_argument('--write-to', metavar='PREFIX', help='review copy: write <PREFIX>_<item>.eml and .html; send nothing')
    g.add_argument('--top', type=int, help='number of transient candidates listed (default notify.TOP_N)')
    g.add_argument('--phase2-run', metavar='DIR', help="the hour's Phase 2 run directory (default: the latest Science_* "
                                                       'directory of the hour under paths.PHASE2_ROOT); one --epochs item only')


def default_out(args):
    from exopipe.phase3.config import CFG
    return CFG.notify.OUT_ROOT


def run(args, run):
    from exopipe.phase3 import cli
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import cells, inputs, record
    from exopipe.phase3.lib.notify import block, peelqa, qa, sources, wideband
    if not args.epochs:
        raise record.Refusal('notify needs --epochs <LST>_<date>')
    items = cells.expand_epochs(args.epochs)
    if args.phase2_run and len(items) != 1:
        raise record.Refusal('--phase2-run names one run directory: give one --epochs item')
    if args.before_phase3 and args.chain_record:
        raise record.Refusal('--before-phase3 is the report of an hour whose Phase 3 has not run: it takes no --chain-record')
    top_n = CFG.notify.TOP_N if args.top is None else args.top
    for item in items:
        lst, date = cells.parse_epoch(item)
        rd = args.phase2_run or inputs.latest_science_dir(lst, date)
        if args.before_phase3:
            _before_phase3(args, run, item, rd)
            continue
        # Gregg 2026-12-17: "there's no point sending the emails until all of these steps are ready" (config notify)
        # (amended: only the steps of notify.HOLD_TIERS, or of a tier that cannot be read, hold it; the others are
        # named in the email as not yet available)
        tiers = tuple(CFG.notify.HOLD_TIERS) + ('unknown',)
        off = cli.epoch_steps_not_allowed(item)
        rec_off = block.record_not_allowed_steps(args.chain_record)
        held = ([f'{n} [{k}]' for n, k, t in off if t in tiers]
                + [f'{n} [this hour\'s chain record]' for n, t in rec_off if t in tiers]
                if CFG.notify.HOLD_UNTIL_ALL_STEPS_ALLOWED else [])
        later = list(dict.fromkeys([(n, t) for n, _k, t in off if t not in tiers]
                                   + [(n, t) for n, t in rec_off if t not in tiers]))
        if run.dry_run:
            print(f'{item}: would build the highlights block and '
                  + (f'write {args.write_to}_{item}.eml/.html' if args.write_to
                     else f'write it under <out>/notify/ (HELD: {len(held)} steps not yet allowed)' if held
                     else 'SEND the email' if CFG.notify.SEND
                     else 'write it under <out>/notify/ (notify.SEND is False: nothing is sent)')
                  + f' (Phase 2 run {rd})')
            continue
        with run.unit(item) as u:
            if not rd or not os.path.isdir(rd):
                raise record.NoInput(f'N1: no Phase 2 run directory for {item} under {CFG.paths.PHASE2_ROOT}')
            u.add_input(rd)
            chain_text, _ok = block.chain_summary(args.chain_record)
            limits = []
            targets, target_note, lim = sources.targets(item, CFG)
            limits += lim
            transients, n_pass, per_tier, lim = sources.transients(item, CFG, top_n)
            limits += lim
            qa_html, lim = qa.phase3_percentiles(item, CFG)
            limits += lim
            iono, lim = qa.ionosphere_rank(rd, item, CFG, run.out_root)
            limits += lim
            qa_html += peelqa.report(item, CFG, args.chain_record, run.out_root)
            # the wideband step's deferred report (post_process_science --defer_email), its own section after the highlights
            wb_html, wb_atts, lim, wb_rec = wideband.report(rd, lst, date, CFG)
            limits += lim
            if wb_rec:
                u.add_input(wb_rec)
            if later:
                limits.append('Not yet available for this hour: '
                              + ('the 10-second and 1-minute forced-photometry lines and the other products'
                                 if any(t == 'snapshot' for _n, t in later) else 'the products')
                              + ' of the chain steps not yet switched on: '
                              + ', '.join(f'<code>{block.esc(n)}</code>' for n, _t in later) + '.')
            html = block.build(item, chain_text, limits, targets, target_note, transients, n_pass, per_tier, top_n,
                               cfg=CFG.notify)
            keep = os.path.join(run.out_root, 'notify', f'{item}_highlights.html')
            os.makedirs(os.path.dirname(keep), exist_ok=True)
            with open(keep, 'w') as f:
                f.write(qa_html + html)
            u.add_output(keep, 'notify_block', test=False)
            # Phase 2's own mailer, in this process: its two module lists are refilled from the run's files
            from exopipe.phase2 import phase2_science_agg as agg
            saved = agg.restore_email_inputs(rd)
            # notify.SEND False (--set notify.SEND=False; the default is True since 2026-12-17), or HELD (a chain step
            # not yet allowed, notify.HOLD_UNTIL_ALL_STEPS_ALLOWED): written, never sent
            copy = (f'{args.write_to}_{item}' if args.write_to
                    else None if CFG.notify.SEND and not held else os.path.join(run.out_root, 'notify', item))
            sent = agg.send_email_report(rd, run_command=saved.get('run_command'), run_duration=saved.get('run_duration'),
                                         lst=lst, date=date, highlights_html=html, phases='Phases 2-3', write_to=copy,
                                         qa_extra_html=qa_html, ionosphere_rank=iono, appendix_html=wb_html,
                                         appendix_attachments=wb_atts)
            n_list = sum(len(r) for _s, r, _n in transients)
            u.note(f'{len(targets)} target rows, {n_list} of {n_pass} filter-passing transient candidates listed; '
                   f'limits: {len(limits)}; '
                   + (f'HELD ({len(held)} chain steps not yet allowed to write production: {"; ".join(held)}); '
                      if held and not args.write_to else '')
                   + (f'NOT sent, written to {copy}.eml' if copy else 'sent' if sent else 'SEND FAILED'))
            if not sent:
                raise RuntimeError(f'N3: the mailer did not send the email of {item} (its log line "Email failed" names '
                                   f'the cause); the block is kept at {keep}')
            print(f'{item}: {len(targets)} target rows, {n_list} of {n_pass} filter-passing candidates listed; '
                  + (f'HELD, {len(held)} chain steps not yet allowed; ' if held and not args.write_to else '')
                  + (f'NOT sent - written to {copy}.eml and {copy}.html' if copy else 'email sent'), file=sys.stderr)
    return record.EXIT_DONE if run.dry_run else run.exit_code()


def _before_phase3(args, run, item, rd):
    """Module docstring, --before-phase3: one hour."""
    from exopipe.phase2 import phase2_science_agg as agg
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import cells, record
    from exopipe.phase3.lib.notify import block, peelqa, qa, wideband
    lst, date = cells.parse_epoch(item)
    name = f'{item}_before_phase3'
    copy = (f'{args.write_to}_{name}' if args.write_to else None if CFG.notify.SEND and CFG.notify.SEND_BEFORE_PHASE3
            else os.path.join(run.out_root, 'notify', name))
    said = f'NOT sent - written to {copy}.eml and {copy}.html' if copy else 'email sent'
    if run.dry_run:
        print(f'{item}: the Phase 2 report before Phase 3 (Phase 2 run {rd}): {said}')
        return
    with run.unit(name) as u:
        if not rd or not os.path.isdir(rd):
            raise record.NoInput(f'N1: no Phase 2 run directory for {item} under {CFG.paths.PHASE2_ROOT}')
        u.add_input(rd)
        iono, limits = qa.ionosphere_rank(rd, item, CFG, run.out_root)
        wb_html, wb_atts, lim, wb_rec = wideband.report(rd, lst, date, CFG)
        if wb_rec:
            u.add_input(wb_rec)
        html = (f'<p><strong>Phase 3 of this hour has not run.</strong> It waits for the new co-adds of LST {block.esc(lst)}; its searches and '
                f'forced photometry, and their email, follow after that.</p>\n')
        if limits + lim:
            html += '<p><strong>Limits and missing inputs:</strong></p><ul>' + ''.join(f'<li>{x}</li>' for x in limits + lim) + '</ul>\n'
        html += peelqa.report(item, CFG, None, run.out_root)
        keep = os.path.join(run.out_root, 'notify', f'{name}_section.html')               # what this step adds, sent or not
        os.makedirs(os.path.dirname(keep), exist_ok=True)
        with open(keep, 'w') as f:
            f.write(html)
        u.add_output(keep, 'notify_block', test=False)
        saved = agg.restore_email_inputs(rd)
        sent = agg.send_email_report(rd, run_command=saved.get('run_command'), run_duration=saved.get('run_duration'), lst=lst, date=date,
                                     write_to=copy, qa_extra_html=html, ionosphere_rank=iono, appendix_html=wb_html,
                                     appendix_attachments=wb_atts)
        u.note(f'limits: {len(limits + lim)}; {said if sent else "SEND FAILED"}')
        if not sent:
            raise RuntimeError(f'N3: the mailer did not send the Phase 2 report of {item} (its log line "Email failed" names the cause)')
        print(f'{item}: {said}', file=sys.stderr)
