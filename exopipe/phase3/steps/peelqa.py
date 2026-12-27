"""exopipe3 peelqa - the hour's diffractive scale and per-antenna response, measured from its sky peel solutions.

Phase 1 peels the bright sources and saves the solutions: a gain per source, antenna, channel and 10-second snapshot. Two
quantities are measured from them. The DIFFRACTIVE SCALE of the ionosphere (exopipe/phase1/diffractive_scale.py): the distance
between two antennas over which its phase differs by 1 rad rms, in meters at 23, 46 and 73 MHz. The BEAM RESPONSE of every antenna
relative to the median of the core antennas (exopipe/phase1/beam_response.py). Each solution file (about 0.6 GB per subband) is
read once and gives a reduction for each of the two; a night's solution files may be deleted later, its reductions stay.

    exopipe3 peelqa --epochs 04h_2026-12-21                       # a closing step of the per-hour chain, before the email
    exopipe3 peelqa --epochs 04h_2026-12-21 --dry-run             # which file each subband would be measured from
    exopipe3 peelqa --epochs 04h_2026-12-21 --fresh --out /data07/gh/x --set peelqa.SOLUTIONS_ROOT=/lustre/pipeline/snapshots_gpu_pipeline
        # on scratch, from another tree of solutions; --fresh because the chain's own command never re-points a path (cli.
        # keyed_path_overrides): for the chain the tree is changed in the committed value (config/steps/peelqa.py)

Per hour: a closing step of the 'epoch' chain (runner.CHAIN_FINALLY), before the hour's email, which is the only reader of what it
writes. It runs whatever the chain's outcome, and its own outcome never changes the hour's nor holds a step up: the email says
"peel measurement failed: <reason>".
Units of work: each subband of the hour (<LST>_<date>.<subband>), one after another, then <LST>_<date>.hour, the fit over the
subbands and the hour's summary of the antenna response. A subband already measured from the same file by the same version of both
tools is not read again (lib/peelqa/stages.already_measured), with or without --resume; --fresh measures it again. An earlier
result that is still valid stays until a new one has passed its content tests, marked with why it was kept: its solution file is
gone and the tool has a newer version since, or the new measurement or fit was refused.
Inputs:  <peelqa.SOLUTIONS_ROOT, else paths.PHASE1_ROOT>/<LST>/<date>/<Phase 1 run>/<subband>/peeling_solutions/
         <subband>_<date>_<LST>_sky.npz, of the Phase 1 run the hour's images were made from (stages.select_inputs);
         data_decisions.csv: an excluded subband is measured, and left out of the fit and of the summary, which name it; an
         hour excluded as a whole (Full, which any excluded subband but 18 MHz makes it) is measured, marked, and not ranked in
         the email.
Outputs: <out>/<LST>/<date>/ (default out: paths.PEEL_QA_ROOT): reduced/ (both reductions of each subband), the hour's record, tables
         and plots of the two tools, and peelqa_<LST>_<date>.json, the hour record. A subband's unit record says in meta
         'measurement' whether BOTH reductions passed their content tests, and of which solution file. Replaced files are moved to
         superseded/, and a new product that fails its content tests stays in unproven/. Nothing is deleted.
Failure modes:
  P1  no solutions saved for a subband: named in the unit and the hour record ("no peel solutions saved for 55 MHz"). When no
      subband has any (all nights up to 2026-12-12) the hour is done with zero measurements (exit 0).
  P2  a solution file that cannot be used (truncated, other content than its name, changed while read), solutions in several
      Phase 1 runs without a Phase 2 log to choose by, or the whole tree of solutions not there: the subband is refused with the
      reason, the hour is fitted from the others and from what was measured before (exit 2).
  P3  a reduction or an hour product that fails its content test, or a fit the tool refuses: that unit is refused (exit 2); an
      earlier one stays.
  P4  anything else: exit 1; the subbands measured before it keep their products and records.
"""
SUMMARY = "the hour's diffractive scale and per-antenna response, from its sky peel solutions"
TIERS = ()
SELECTORS = ('epochs',)
CONFIG = ('peelqa', 'paths')
WRITES = True


def add_arguments(p):
    pass


def default_out(args):
    from exopipe.phase3.config import CFG
    return CFG.paths.PEEL_QA_ROOT


def run(args, run):
    import os

    from exopipe.phase1 import diffractive_scale as ds
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import cells, record
    from exopipe.phase3.lib.peelqa import stages
    if not args.epochs:
        raise record.Refusal('peelqa needs --epochs <LST>_<date>')
    ds.no_hugepage_madvise()
    for item in cells.expand_epochs(args.epochs):
        lst, date = cells.parse_epoch(item)
        chosen, where = stages.select_inputs(lst, date, CFG)
        hour_dir = os.path.join(run.out_root, lst, date)
        print(f'{item}: solutions under {where["solutions_root"]}; {where["rule"]}', flush=True)
        if run.dry_run:
            for s in chosen:
                held = stages.held_reductions(run, f'{item}.{s["subband"]}', s)
                stands = stages.already_measured(run, s, held)
                print(f'  {s["subband"]}: ' + (f'already measured {stages.measured_utc(held)}' if stands else
                                               s['reason'] or f'measure {s["path"]}'))
            continue
        cache, entries = {}, []                 # the antenna positions, read once for the hour
        for s in chosen:
            entries.append(stages.measure_band(run, item, s, hour_dir, cache))
            e = entries[-1]
            print(f'  {s["subband"]}: ' + (f'refused: {e["reason"]}' if e['status'] == stages.BAND_REFUSED else
                                           e['reason'] or e['status']), flush=True)
        rec, u = stages.measure_hour(run, item, entries, where, hour_dir)
        d = rec['diffractive_scale'] or {}
        print(f'{item}: {u.status}; {rec["n_measurements"]} of {len(entries)} subbands measured; '
              + (d.get('status_text') or d.get('refused') or rec.get('reason') or u.reason or rec['status']), flush=True)
    return record.EXIT_DONE if run.dry_run else run.exit_code()
