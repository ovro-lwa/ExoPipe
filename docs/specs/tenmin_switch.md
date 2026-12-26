# The 10-minute switch procedure: nine LST hours re-searched under the envelope size rule

Procedure for putting the 10-minute re-search of nine LST hours into production (route R1: quarantine, then new catalogs in
their place). Code: `lib/search/sublst_switch.py` (the promotion), `lib/catalog/place_staged.py` (the placing of the staged
builds), `lib/catalog/tier_sublst.py` (the all-nights build),
`lib/catalog/deep_omission.py` (the re-rate), `lib/catalog/grouping_stage.py` (the regroup), `lib/serve/tenmin_removals.py`
(the removals gate). Standing tests: tests/test_search_sublst_switch.py, test_place_staged.py, test_staged_rebuild.py,
test_perhour_allowance.py, test_catalog-tiers.py, test_deep_omission.py, test_tenmin_below_floor.py, test_catalog_grouping_stage.py,
test_tenmin_removals.py. Refactor chat, 2026-12-23.

Nothing on this page runs without the refactor chat's explicit go. The per-hour chain is paused from step 2 to step 13.

## Why

The nine LST hours 13h, 14h, 15h, 16h, 18h, 19h, 20h, 21h and 23h were first searched at 10 minutes with the older size rule
(one lower limit of 1.5 beams). Gregg ruled that the later "envelope" rule applies, a size limit measured from pulsars as a
function of signal-to-noise ratio. The nine were searched again in full, 9 LSTs x 18 bands x Stokes I and V = 324 cells, under
`/lustre/gh/main/tenmin_research_20261217`. The other 15 LSTs keep the older fixed thresholds (1.5 beams, above 8 sigma) until
their own 10-minute re-search (`search_sublst.SIZE_RULE_BY_LST`; Gregg 2026-12-14, "Both approved"); they are not part of this
switch.

On 2026-12-25 Gregg switched on size limits of their own for Stokes V: a Stokes V detection is judged by the sizes of pulsars
measured in Stokes I, no longer by injected sources. The 162 Stokes V cells of the nine were searched with the injected-source
limits, so they are searched once more before anything else (step V), and the nine catalogs are built again from them.

The decision (refactor chat, 2026-12-22): route R1. The production cells and the catalog generation built from them are moved
whole into a quarantine Run, and the re-searched cells are renamed into their place. The nine catalogs were built beforehand in
scratch (the staged builds), by production's command, from the cells and inputs production has after the promotion. Since
2026-12-23 (refactor chat) they are copied into production's place by a stage of their own, which first shows that the same
command would give the same result there. Building again in production's directories stays as the fallback (step 5).

Rulings behind the switch (clv15 fix_ledger.csv), and where each is implemented:

| Ruling (Gregg, verbatim where quoted) | Implemented in |
|---|---|
| R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-UNDER-ENVELOPE-SIZE-RULE: "The newer \"envelope\" rule" | `search_sublst.SIZE_RULE_BY_LST`; calibration size_envelope_sublst.json, md5 7e7da6dfcda065d8379e104d74d064fb; steps 4-5 here |
| R-GREGG-20261219-ENVELOPE-SIZE-CUT-BELOW-8SIGMA-AND-ON-STOKES-V-APPROVED | the same rule; approvals/tenmin_envelope_20261219.csv. The Card 5 text of clv15 PHASE3_ARCHITECTURE.md (lines 1072-1079) is not updated yet; owner: refactor chat |
| R-GREGG-20261219-SEARCH-TIER-GATE-EXTENDED-TO-SERVED-10MIN-ROWS: "... fine, go with your recommendation." | approvals/tenmin_search_tier_20261219.csv, the removals gate (step 12) |
| R-GREGG-20261219-CUMULATIVE-DROP-PER-LST-SIZE-RULE-APPROVED: "Fine." | `lib/serve/sublst_build.merge_call`, `lib/catalog/wraps/sublst_rejudge_per_lst.py` |
| R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED: "Agreed" | the exact 25 deg floor; approvals/tenmin_elevation_exact_20261219.csv; for the catalogs nobody rebuilds, the below-floor list (step 6) and the check on the finished cumulative (step 12). Its second half, the rows to be admitted again, is not done for the other 15 LSTs: see "The 15 LSTs not rebuilt" |
| R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS, answers 1-4: "Approved." / "Accepted." / "Remove." / "Remove" | approvals/tenmin_items_20261222.csv: 98 detections, each entry for one named detection and one named cause (step 12) |
| AMEND-20261222-ELEVATION-CONVENTIONS-A4-A5-LOWER-LIMIT-23P5-AND-RECORD-OFF-REFUSES-AT-RISK-ROWS (refactor chat) | the band-key clamp [23.5, 25) deg in conform, window tie and complete-parent filter; its record is required by steps 6 and 7 |
| R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-MULTIPLES-TABLES-STAND-DIFFRACTIVE-SCALE-FROM-SOURCE-MOTION, answer 6: "Yes" | `search_sublst.SIZE_ENVELOPE_V`: size_limits_v_sublst.json, md5 cc050e30e44a4d568a41195813f030ab, judges Stokes V at the nine; step V; approvals/tenmin_v_size_limits_20261225.csv, 353 detections and 41 sources, cause "envelope" (step 12) |
| R-GREGG-20261225-YES-TO-ALL-AND-ASK-ABOUT-RULES-NOT-SOURCES-ONLY-LABELED-REAL-IS-ASKED, question 4: "yes to all" | `catalog_grouping.SAME_WINDOW_AFTER`: the same-window step of the grouping, Stokes I of both tiers (step 7) |
| R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS, ruling (2): "frozen ones from earlier nights everywhere" / "Approved."; the refactor chat, 2026-12-22, for a rebuild of an existing LST | the bright-parent table's noise values: `catalog_conform.REBUILD_NOISE_MD5`, option `--sublst-noise-from` (step 5); required by steps 6 and 7 |

## Terms

- **Switch tree, switch commit**: a clean, detached worktree at the v2 commit that contains this procedure and the
  allowance entries of step 0. Every command below runs in it.
- **The nine**: 13h 14h 15h 16h 18h 19h 20h 21h 23h. **SFX**: `<LST>_B`, and `B` alone for 19h.
- **CAT** = /fast/gh/main/phase3/sublst_catalogs; **TR** = /data07/gh/phase3/transients; **JOBS** =
  /lustre/gh/main/exopipe_ops/refactor_20261012/perhour_backlog_20261215 (the feeder's directory).
- **STAGED** = /data07/gh/claude_tmp/tenmin_staging_20261222/cd7030d91, the staged builds catalog_<SFX>; each holds its own
  collect and state directories, logs and lock under `_side/`.
- **Quarantine Run**: Run_TENMIN_SWITCH_20261222, for the cells under /lustre/gh/main/phase3/sublst/_quarantine, for the
  catalogs under /fast/gh/main/phase3/_quarantine. **CATQ** = /fast/gh/main/phase3/_quarantine/Run_TENMIN_SWITCH_20261222.
- **Night directory**: one appended night of one LST hour, TR/sublst_nights/<LST>_B/<YYYY-MM-DD>.

Command prefix, written `X3` below. Run on lwacalim07, from the switch tree:

    cd <switch tree> && EXOPIPE3_SITE=/lustre/gh/main/exopipe_ops/exopipe3_site.py PYTHONPATH=<switch tree> \
      PYTHONDONTWRITEBYTECODE=1 NUMPY_MADVISE_HUGEPAGE=0 taskset -c $(bash /lustre/gh/main/exopipe_ops/node_free_cores.sh) \
      /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 -m exopipe.phase3

Long steps start detached (`setsid nohup ... < /dev/null > <log> 2>&1 &`) with their pid and log written to the ledger row.
No command here takes `--set search_sublst.SIZE_RULE=...`: that key ended with 71a69f95, and the rule of each LST is
`SIZE_RULE_BY_LST`. The drivers of 2026-12-17 still pass it and are not reusable as they are.

## Steps and wall times

Measured times name their source. "Not measured" means that no run of this step exists on production's data.

| Step | What | Key | Wall time |
|---|---|---|---|
| V | The 162 Stokes V cells of the nine searched again, in the re-search's own root | none (not a production root) | 54.5 h of search by the records of 2026-12-17 to 12-19: 27 h with 2 cells at a time, 18 h with 3, 14 h with 4 |
| 0 | Preconditions | - | minutes |
| 1 | Drain the retry list on the old commit, then empty it | - | 45 jobs listed on 2026-12-22; depends on the feeder |
| 2 | STOP file; wait for running items; look for legacy writers on every node | - | up to one item (longest pages step measured: 181.5 min) |
| 3 | `promote-plan` | none (read-only) | about 160 min for two full reads (90 + 72 min, 6 readers); less with a carried plan |
| 4 | `promote` | search:sublst:promote | not measured; the copies are about 183 GB, the re-read about 72 min |
| 5 | The nine staged builds placed, one at a time | catalog:sublst:place | not measured in production. Trials into a scratch root on the local disk that holds the staged builds: 13h (212181 files, 11 GB) 117 min, the files not in memory and the directories still listed one at a time; 14h (79424 files) 2.2 min, everything in memory. Plan at most 2 h per LST |
| 5, fallback | All-nights rebuild of an LST, compared with its staged build | catalog:sublst:allnights | 31.4 h for all nine (13h 9.6, 14h 2.9, 15h 3.9, 16h 2.8, 18h 2.4, 19h 2.2, 20h 2.0, 21h 3.6, 23h 2.0; production records, 13h with 1-2 workers) |
| 6 | Re-rate of the nine, every other row carried | catalog:sublst:omit-splice | not measured; the 24-LST base run took 12.2 min |
| 7 | Regroup | catalog:sublst:regroup | not measured; an incremental grouping takes 1.6-1.7 min |
| 8 | Builds of all 24 LSTs | catalog:sublst:rebuild | 2.9 h (2026-12-17) |
| 9 | Table filter | catalog:sublst:tablefilter | 31 min for 23 LSTs (2026-12-17) |
| 10 | Pages from the frozen catalogs, 24 LSTs | pages:sublst:replace | 14.4 h (2026-12-17/18) |
| 11 | Night builds and views; pages of the appended nights | catalog:sublst:epoch, pages:sublst:epoch | 47 min + 81 min (23h 2026-12-08, 2026-12-22) |
| 12 | Cumulative serve | not entered, see step 12 | not measured in v2; the old script took 5.4 h to 18.6 h |
| 13 | Feeder restart | - | minutes |
| 14 | Audit, first post-switch checks, closing commit | none (read-only) | one full read of the quarantine, about 90 min |

The measured times of steps 2 to 11 add up to about 26 h without step 5; its placings add at most 2 h per LST (57 h
in all with the fallback for all nine);
steps 4, 6 and 7 come on top. The heavy-stage lock
(/fast/gh/main/phase3/sublst_heavy.lock) is held for each rebuild, so no two of them overlap and no night pass runs beside
them.

### What remains, in order (2026-12-25)

Nothing below has run in production, and no key of this procedure is entered. "Scratch" is the private mount namespace of step
0.2: production read-only, and the re-searched cells and staged builds shown at production's paths.

| # | What | Command | Time | Content test |
|---|---|---|---|---|
| 1 | The Stokes V size limits for the 10-minute tier (Gregg 2026-12-25, answer 6: "Yes"), with approvals of their own | done: pull request 333, merged on 2026-12-25 | - | its own |
| 1b | The 162 Stokes V cells of the nine searched again under those limits (step V). Every present staged build and its control end with it | step V | by step V's estimate: 27 h with 2 cells at a time, 18 h with 3, 14 h with 4 | class `v_limits_search` on each cell |
| 2 | This gate's rule and entries (answers 5 and 7), merged into v2 | the pull request | - | tests/test_tenmin_page_losses.py |
| 3 | Decisions still open: the sources that leave the multiples pages (step 12, "Not approved"), and question 6 (step 12, "What answer 5 does not cover"), put to Gregg on 2026-12-25, waits for the answer | the ID of his ruling in the record's `waits`, with its new sha256 | - | the gate refuses each until then |
| 4 | The switch commit is chosen. From here to step 12 no commit may change code or configuration that step 5 counts as the catalog's (the lists of keys and the serving, config/steps/serve.py and lib/serve, are not counted: rows 7 and 9 to 14 are later commits) | `git worktree add --detach <switch tree> <commit>` | minutes | step 0 |
| 5 | All nine staged builds, built again in scratch at the switch commit from the new cells. A build made by the switch commit needs no control | the fallback command of step 5, per LST, with production's paths shown over the scratch root | 31.4 h one after the other (production records); about 22 h two at a time (2026-12-22 to 12-23) | the nine stages' tests |
| 5b | Only if a commit after row 5 changes code that step 5 counts: the 20h built again as the control of row 5's builds. The control of 2026-12-23 (commit 741df4cb) is VOID at v2 0d0db188 already: config/steps/masters.py, lib/masters/tests_sublst.py, lib/frames/tests_snapshot.py and lib/snapshot_engine.py changed since, the first in a comment only, and step 5 refuses | the same command, `--lsts 20h` | 3.1 h beside one other build (2026-12-23) | equal to the staged 20h, class `staged_rebuild` |
| 6 | The counts made again in scratch: placings, steps 6, 7 and 8, the merge of step 12 | `p19/count_run.sh place <LST>...`, then `rest` (the refactor chat's scratch tool) | 10.5 h (2026-12-23 to 12-24: 6.8 h, 12 min, 3 h 28 min) | the gate's report on that version |
| 7 | The new record of the counts, its differences from the committed one read row by row, then committed with its sha256 in `serve.SUBLST_REMOVALS_RECORD` | `python3 -m exopipe.phase3.lib.serve.tenmin_page_losses <version> <out.json>` | 2.4 min with the files in memory, 7.8 min without | the gate's report then says "the same rows, each by the same cause" |
| 8 | Steps 1, 2 and 3 | there | step 3 160 min | there |
| 9 | Key commit `search:sublst:promote` with its sandbox run; step 4 | there | not measured (183 GB of copies, 72 min of reading again) | there |
| 10 | Key commit `catalog:sublst:place`; step 5 for each of the nine. `catalog:sublst:allnights` only if the fallback is needed | there | 3 min to 2 h per LST (scratch, 2026-12-23: 6.8 h for the nine); each dry form 264 to 429 s | there |
| 11 | Key commit `catalog:sublst:omit-splice`; step 6 | there | 5 min (scratch) | there |
| 12 | Key commit `catalog:sublst:regroup`; step 7 | there | 7 min (scratch) | there |
| 13 | Steps 8, 9, 10 and 11 (keys entered) | there | 2.9 h, 31 min, 14.4 h, 128 min | there |
| 14 | Key commit `serve:sublst:replace` with `serve:sublst:switch-to`; step 12: build, dry run, switch | there | not measured in v2 (old script 5.4 h to 18.6 h) | there |
| 15 | Steps 13 and 14, then the closing commit | there | minutes; 90 min | there |

Each key enters by its own commit, on the refactor chat's word, after its sandbox run on the switch commit. A key changes only
the lists of keys in config/shared.py, which step 5 does not count as a change of the code.

### Step V. The Stokes V cells of the nine searched again

A verdict recomputed from the recorded sizes is not enough at this tier. It gives the removals: in 8 cells searched again as a
sample (2026-12-23; 658 Stokes V detections kept before), 29 of the 30 it removed, the 30th within the recorded decimals of its
limit, and no detection changed for any other reason. But below a fitted S/N of 5 the new limits are wider than the old ones,
and 13 detections entered that the old size test had removed. The search measures a detection's Master structure, body
distances and photometry only after the size test, so for these the old ledgers hold no values to judge.

Run from the switch tree, on the nodes and with the number of cells at a time (N) that the refactor chat sets. Of the cells still
under the old limits, the longest first; the list is made on each node when it starts, and again after an interruption:

    python3 -c "
    import glob, json, os
    R = '/lustre/gh/main/tenmin_research_20261217'
    u = []
    for p in glob.glob(R + '/search_B/*_V/transients/Run_*/size_rule.json'):
        c = p.split('/')[-4]
        if json.load(open(p))['md5'] != 'cc050e30e44a4d568a41195813f030ab':
            u.append((json.load(open(R + '/_records/search/sublst-B_' + c + '.json'))['wall_s'], c))
    print(*[c for _w, c in sorted(u, reverse=True)], sep='\n')" > <list>

    xargs -P N -I{} sh -c 'X3 search --tier sublst --cells {} \
       --out /lustre/gh/main/tenmin_research_20261217 --fresh > <log dir>/{}.log 2>&1' < <list>

With two nodes, give each every second line of one list. One cell per process: the search refuses more workers in this form.
`--fresh` moves the present cell to `_superseded/sublst-B_<cell>_<UTC>` of the same root when the new one is complete, so a
search that stops leaves the present cell in place. Each cell uses 6 processes and 4 threads (`IDENT_PROCS`,
`SEARCH_THREADS`), holds a lease of 100 GB of the node's memory and works in node scratch. The new cells take about 1 TB on
Lustre (13,067 windows of 75 MB); the superseded ones keep theirs.

Content test, for each of the 162 cells: class `v_limits_search`,

    validate.run('v_limits_search', '<root>/search_B/<cell>', before='<root>/_superseded/sublst-B_<cell>_<UTC>')

It compares the two searches: they hold the same detections with the same measurements in the same windows; every detection the
recorded values put over the present limits is removed for that reason and no other is lost; and each one that enters had been
removed by the old size limits and is within the present ones. It also tests the new cell on its own:

- every row names the present limits and carries their values at its S/N and the verdict they give, and no kept detection has a
  removing verdict;
- the windows searched are the ones the search's own record admitted, less those it refused;
- in every window the number of detections the search counted (`n_ident5` of `v_deep_images.csv`, a file apart from the ledger)
  is the ledger's. So a ledger without a row passes only when each admitted window is listed there with a count of 0: that tells
  a cell with no detection from a search that was cut short;
- `master_catalog.csv` holds exactly the kept detections of the ledger.

The step is complete when all 162 pass and the list above is empty. Then `promote-plan` (step 3) is run again in full: it
refuses a Stokes V cell searched under any other limits.

207 served Stokes V detections whose removal was approved on 2026-12-19 pass the new limits by their recorded sizes (fitted S/N
below 5). The new search keeps them if no later test removes them: 11 of them lie in the 8 sample cells, 10 were found again and
all 10 were kept. Step 12 then reports their approvals as unused. One that another test removes refuses there until that removal
is approved.

The staged builds of 2026-12-22 (d7030d91) read the superseded cells, and step 5 refuses them. All nine are built again from the
new cells, on the switch commit, before step 0; 31.4 h by the times of the fallback below.

### Step 0. Preconditions

1. The refactor chat's go, given after Gregg's answers (2026-12-22, above) and after the staged counts.
2. All nine staged builds are finished, on the switch commit's catalog code. Every served detection they lose is one of the
   approved ones. A loss outside the approvals stops the switch and goes to the refactor chat. The builds were made by an
   earlier commit (d7030d91). They count when 20h, built again whole (all nine stages) by the switch commit's production
   command, equals its staged build: the CONTROL of step 5. Content test of each staged build: its nine stages done and their
   recorded tests passed again, the pinned noise values, no row below 25.0 deg at its position or at its peak.
   The control runs in a scratch root shown at production's paths (a private mount namespace with production read-only and
   the re-searched cells over production's), so its files name production's paths. It is also compared with the placed form of
   the staged 20h in the same root, file for file, the five path-bearing files included. An edit of an input after a
   staged build was made voids the build: step 5 refuses it, and that LST is built again. For data_decisions.csv this holds only
   for the rows that can concern that LST (step 5).
   On 2026-12-25 the control of 2026-12-23 no longer holds at v2 (above, row 5b).
3. The allowance entries `search:sublst:promote`, `catalog:sublst:place`, `catalog:sublst:allnights` (the fallback),
   `catalog:sublst:omit-splice` and `catalog:sublst:regroup` are in `paths.PRODUCTION_WRITES_ALLOWED` (config/shared.py). Each
   enters by its own commit, which cites its sandbox run. On 2026-12-23 none of the five is entered. These lists are not part of
   what step 5 calls the same code; any other change of config/shared.py is, and needs a new control.
4. The deep refusal record is still the one the base table was rated on: 842 files, digest 80e60c2f... (equal at
   2026-12-22T15:58Z). Another digest means that the carried rows and the re-rated rows would rest on different deep
   catalogs. The re-rate refuses then, and the refactor chat decides.
5. No night of the nine was appended to the grouping except 23h 2026-12-08 and 2026-12-10, which the regroup of step 7
   leaves out. List the night directories of the present record, TR/grouping_sublst/_records/catalog/Run_SLSTB.group.json
   (`meta.input_nights`; 35 in the record of 2026-12-22T23:10Z).
6. Space: 1 TB free on /data07 after 183 GB of copies (2.6 TB free on 2026-12-22); on /fast about 38 GB for the catalogs plus
   41 GB of page staging (252 GB free); the moves on Lustre need none. MemAvailable at least 150 GiB before step 12.
7. A ledger row states why, the outcome, "complete when" (step 14), the consequence and the code that changes.

### Step 1. Drain the retry list on the old commit

The feeder tries each job of JOBS/retry_list.txt once per code commit. Those jobs carry the stored
`--set search_sublst.SIZE_RULE=production`, which refuses at the switch commit. So:

1. leave the running feeder on its present commit until every listed job has ended;
2. then comment out every line of retry_list.txt.

What still has to run after the switch is submitted as a new job, never as a retry. Do not move the feeder to a commit at or
after 71a69f95 before the promotion: the appends of the nine LSTs would refuse there (`epoch.size_rule_of_the_base`).

Content test: `grep -vc '^#' retry_list.txt` prints 0, and each job formerly listed has an ended item record.

### Step 2. Pause the per-hour chain

1. `touch JOBS/STOP`. The feeder reads it every 300 s and submits nothing more; items already running go on.
2. Wait until every per-hour item has ended (`X3 run status`; the item records under /lustre/gh/main/exopipe_ops/jobs).
3. On every calim node look for a legacy writer of the cells (`search_sublst.SWITCH_LEGACY_WRITERS`: sublst_run_lst.sh,
   sublst_run_lst_nocat.sh, sublst_search_pass.sh, sublst_catalogs.sh, sublst_publish_lst.sh, sublst_resume_from_*.sh,
   sublst_rebuild_*.sh), by `ps -eo pid,user,args`. The promotion looks on its own node only. The hazard is
   exopipe_ops staged_20261011_frozen_code/sublst_run_lst.sh line 48: its clean-start test passes while a cell is between its
   quarantine and its promotion.
   The link census of step 3 reads the trees of `SWITCH_CENSUS_ROOTS` on this node. Links to the cells from another node's
   disks, or from a scratch tree on Lustre, are not in it: they show the new generation after step 4.

Nights that arrive during the pause run afterwards. The STOP file stays in place until step 13.

### Step 3. The promotion's plan (read-only)

    X3 search --tier sublst --stages promote-plan --out <scratch plan dir> [--promote-plan <earlier plan dir>]

It runs every check of the promotion, takes the census of all links into the 324 cells and into the nine catalog directories,
and writes the md5 of every file to be moved. `--promote-plan` carries the md5 of each file whose inode, size and times have
not changed since an earlier plan. The checks are listed in the docstring of lib/search/sublst_switch.py. On 2026-12-22 the
research search was complete: 324 cells, 0 input windows unaccounted for, 0 changed inputs. In 23h, 36 cells have windows
added after the search, all of 2026-12-08.

Content test: class `switch_promotion_plan` on plan.json, run by the stage itself.

### Step 4 (P). The promotion

    X3 search --tier sublst --stages promote --promote-plan <plan dir> --out /lustre/gh/main/phase3/sublst

Six parts, each resumable; the same command run again leaves finished parts as they are:

- A. The 23h night directories of 2026-12-08, 12-09 and 12-10 are made self-contained: each link into a production cell
  becomes a copy, and later links to the same file become hard links to that copy.
- B. 23h 2026-12-09 is renamed to TR/sublst_nights/_superseded/23h_B/2026-12-09.Run_TENMIN_SWITCH_20261222. It is not in the
  present grouping, and the night is searched again in step 13.
- C. The catalog generation of the nine (catalog_, collect_ and state_<SFX>; 19h: catalog_B, collect_B, state_B) is renamed
  into the quarantine on /fast.
- D. For each cell: the production cell is renamed into the quarantine, every link into it is re-pointed there, and the
  re-searched cell is renamed into its place.
- E. The search records follow their cells: the production records of the 324 units go to the quarantine, and the
  re-search's are copied in with their times.
- F. The second census: no link of the older generation resolves into a new cell. Then every promoted file is read again and
  compared with its md5.

Content test: class `switch_promotion` on the quarantine Run's promotion.json, run by the stage itself. Nothing is deleted.

What the promotion takes out of 23h: December windows exist in four production cells only, 82 MHz I and V (17 image rows
each, nights 2026-12-08 to 12-12) and Blue I and V (10 each, 12-08, 12-10, 12-11). The windows of 12-08 and 12-10 remain in
their night directories. The other nights are searched again in step 13.

From here on production has no all-nights catalog of the nine until step 5 ends for each. The served pages do not change.

### Step 5. The staged builds in production's place

For each LST, one at a time:

    X3 catalog --tier sublst --stages place --lsts <LST> --place-staged STAGED/catalog_<SFX> \
       --place-control <control>/catalog_20h_B=STAGED/catalog_20h_B --cores none

`--dry-run` makes the checks alone. The stage reads the staged build and writes CAT/catalog_<SFX>, CAT/collect_<SFX> and
CAT/state_<SFX>, each only from absent. Its journal is CAT/_placing/<SFX>: the plan, the manifest (sha256 of every source and
copy), the unit record `<LST>_B.place`, and the build's own chain log and parents check. Once that record is done, a later run of
the command writes its outcome, a refusal too, into a record beside it (`<LST>_B.place.again_<UTC>`). When the last such record
says that a placed directory was found changed, steps 6 and 7 refuse until a later run finds it as placed. The staged build
stays as it is until the switch is closed. A build made by the switch commit itself needs no `--place-control`.

The control 20h is built once, after both pull requests of the switch are merged (the serve keys, 265, then the placing, 325),
on the commit that holds both: each of them changes config/shared.py, which every stage's record names.

Before it writes anything it refuses unless all of these hold:

- **Code.** The nine stages were made by the switch commit's code, or by the same code, stage by stage, as the staged 20h that
  equals the control (class `staged_rebuild`, run here again). The code is every exopipe module and exopipe_ops script that a
  record names. Not counted: the command's entrance, the serving, archive and chain modules, the placing itself, and the lists of
  allowance keys, because none of them can change a catalog.
- **Settings.** No stage of the staged build, of the control or of the control's staged build ran with a changed setting, except
  the numbers of workers and shards of the fallback's command below; none was waived or had injected sources.
- **As its stages left it.** Every file is the one that the last stage that wrote it recorded, and no stage ran again after a
  later one. The records name no checksum of the cutouts and their pictures (`candidates/`, nearly all files of a build), nor
  of the refusal lists, the provenance tables, the parent catalogs and the logs: one of these edited after the build is not seen.
- **Inputs.** The search results of the 36 cells and every other input the nine records name have the recorded content now.
  data_decisions.csv may have changed for other LSTs: the stage reads the recorded version from the git history of clv15 and
  compares every row that can concern this LST, whatever its verdict and tags. That is each row whose LST field is this LST or is
  not the name of an hour. (The exclusion rule itself knows no wildcard: it excludes by the exact LST name.) Equal rows go on;
  the record of the placing gives both checksums and the number of rows compared (`meta.data_decisions`). A row that differs, or
  a recorded version that no commit holds, refuses. All of this is read again after the copy, before the record is done.
- **Content.** The content tests of the nine stages pass on the staged build. Every detection that the deep omission keeps is in
  exactly one of the catalog and its removal lists, and every row is at 25.0 deg or higher by its exact elevation.

What it rewrites: the path columns and keys of the five files in the table below, the links into the build, and the paths of
the products in the unit records. What a record says of the run that made it (command, notes, log names) stays, with one more
key: `placed`, "placed from <staging path>, built at <commit>, <time>". The logs stay as they are. Any other file, link or
record key that holds a path beside the staging directory refuses; every byte copied is searched for it.

Content tests, by the stage itself, at the production path: every file and link against the manifest (class `placed_build`),
the directory against the staged build (class `staged_rebuild`), and the nine stages' own tests again. Until its record is
done, steps 6 and 7 refuse the directory.

What reads those paths outside exopipe: exopipe_ops writes the path columns (p3s3_merge.py, sublst_fit_positions.py,
sublst_pertie.py) and reads them again only in one-off comparison scripts of 2026-10 and 2026-11; nothing in clv15 names them
(git grep, 2026-12-23).

**When it refuses.** For a changed input or a failed test, and for a code difference without a control that is equal: build
the LST again, in scratch on the switch commit (then place it), or in production by the fallback. Do not edit a staged build. If an
input changed during the copy, the directories are in place without a finished record: move them into the quarantine Run first.

**Fallback: the all-nights rebuild in production**, with the worker settings of the staged builds:

    X3 catalog --tier sublst --lsts <LST> --cores none \
       --stages preflight,merge,tier-rules,tie-pulsars,conform,fitpos,select,tie,veto \
       --sublst-noise-from CATQ/catalog_<SFX> \
       --set catalog_sublst.PERTIE_SHARDS=3 --set catalog_sublst.PERTIE_WORKERS=3 --set 'catalog_fitpos.NPROC[sublst]=3' \
       --set "runner.ENV_DEFAULTS={'NUMPY_MADVISE_HUGEPAGE': '0', 'P3S3_MERGE_COPY_WORKERS': '3'}"

The key writes a catalog directory only from absent, or resumes one that it wrote itself. It never writes over a placed one.

The command starts from an absent directory: preflight makes it (until 2026-12-25 it stopped there with an error, because the
parent check runs in that directory). When preflight refuses, it takes the directory away again if it is still empty: step 5
places a staged build only where the production path is absent.

**What a commit does to staged builds.** Every build is made again after the Stokes V cells are searched under their size
limits, so the catalog's code may change until the first of those builds starts, and not from then until step 12 is done. The
corrections of 2026-12-25 are of that interval:

| Correction | File | Counted as the catalog's code (Code, above)? | Changes a build's content? |
|---|---|---|---|
| preflight makes the build's directory, and removes it when it refuses and it is still empty | lib/catalog/tier_sublst.py | yes, all nine stages' records name it: voids every staged build made before it, and the control of 2026-12-23 | no |
| a repeated per-hour stack unit stands although the stacking script was edited since; the message names it | lib/masters/tier_sublst.py | yes, eight of the nine stages' records name it (not preflight's): voids them as well | no: per-hour chain only |
| a label is placed by its detections, else by the chance of a coincidence at its position | lib/catalog/grouping_stage.py | yes, all nine stages' records name it: voids them as well | no: the serving's label carry only |
| a repeated per-hour alignment unit does not stand when a window stack is newer than its log or its residuals | lib/flow/sublst_nonmember_refine.py | no: no stage's record names it | no: per-hour chain only |

"Voids" means that step 5 refuses the build until a new control, built at the new commit, is equal to its staged build.

Start each LST only when MemAvailable is at least twice the peak memory of the staged 13h build, the largest of the nine
(resident memory summed over its process tree; the report of the staged builds gives the number).

`--sublst-noise-from` names the LST's catalog directory that step 4 C moved. The bright-parent table compares a parent's flux
with one noise value per LST, band and Stokes, the median frame noise of the catalog's rows. The values recorded by the catalogs
built 2026-12-09 to 12-12 judge every appended night, and a rebuild is judged by the same values, not by medians of its own
rows: on 19h, recomputed medians would remove 11 served detections although neither the detection nor the Master changed. The
conformance reads that directory's conform_table_noise.csv, whose md5 must be the one of
`catalog_conform.REBUILD_NOISE_MD5`, and copies it byte for byte into the new catalog directory. The unit record
names the file and its md5 (`table_noise_frozen_from`, `table_noise_md5`). Step 9 reads the same values. It refuses, before the pass writes anything, without
the option, for another md5, or when that directory's conformance is not done; and in the conformance, when a (LST, band,
Stokes) of the rebuild has no recorded value. It never falls back to recomputing.

Content test of the fallback, right after the veto and BEFORE step 8 writes anything else there: class `staged_rebuild`,

    validate.run('staged_rebuild', 'CAT/catalog_<SFX>', staged='<staged root>/catalog_<SFX>')

It requires the same files and links on both sides. Every file must be equal byte for byte, except for these columns and keys:

| File | May differ | Why |
|---|---|---|
| merge_provenance.csv | attempt_dir, merged_utc | path; time |
| refusals_provenance.csv | source_attempts | path |
| fit_positions_record.csv | frame, cutout | paths |
| pertie/pertie_frame_fits.csv | image; repeated rows | path (a scratch directory with a random suffix); see below |
| fit_positions_summary.json | catalogue, out, seconds | paths; time |
| links iresid, vresid, sigstack, v110_products, parent_catalogs | the directory part of the target | path |

**The number of rows of pertie_frame_fits.csv differs when a stage ran twice on one side.** Production's `sublst_pertie.py`
adds each run's fits to the file and names a fit by its image's path, reference RA and reference Dec. The path holds the
run's own scratch directory with a random suffix, so the same fit made again counts as a new one. On 19h, tie-pulsars writes
3,970 rows and tie 27,500; two correct builds held 31,470 rows and 35,440 rows, the second with tie-pulsars run twice, and
both hold the same 28,116 distinct rows. The test therefore compares the distinct rows, in every column, with the image by
its file name. It also fails when one build holds two rows of the same image name, reference RA and reference Dec with
different values in any other column.

Paths are compared by their last name. Not compared: catalogs.log, leakveto.err, pertie/pertie.log, `_records/`, `_side/`.
Use the staged builds' worker settings, because the row order of the pertie/ tables may depend on the number of shards (not
measured). A difference stops the switch and goes to the refactor chat with the first differing file. Do not re-run to make
it go away.

### Step 6. The re-rate

The deep omission is decided again for the nine only, on their rebuilt catalogs. The rows of the other 15 LSTs and the
verdicts of all appended nights are carried byte for byte:

    X3 catalog --tier sublst --stages omit --omit-splice --lsts 13h,14h,15h,16h,18h,19h,20h,21h,23h \
       --omit-lst-dir 13h=CAT/catalog_13h_B ... --omit-lst-dir 19h=CAT/catalog_B ... --omit-lst-dir 23h=CAT/catalog_23h_B

Output: TR/deep_omission_sublst_B_switch/deep_omission.csv with its coverage record, dropped rows, summary,
deep_omission_splice.json and the below-floor list, deep_omission_floor.csv. It refuses when an LST's rebuild is unfinished,
when its conform, pulsar-tie or window-tie unit has no clamp record, when its conformance was not judged by the recorded
noise values (step 5), when the refusal record's digest changed (step 0.4), or over a finished splice.

**The below-floor list.** The regroup takes in the catalogs of 15 LSTs and the appended nights as they are, and they hold
detections below 25 deg; the 15 catalogs were built with the older elevation formula. The ruling holds for every served row,
so the switch may not carry them on. The stage computes the exact elevation of every row of every catalog directory the
regroup will take in: the 24 LST directories and the night directories of the present grouping record, without the two 23h
nights that step 7 leaves out. A row is listed when it is below 25.0 deg at its fitted position or at its peak, the two
positions a rebuild judges, at the middle of its own window. A row without a window time or without a finite elevation
refuses. A rebuilt LST must hold no such row; one that does refuses. No LST is named in the code, so the list stays right if
one of the 15 is rebuilt first. On 2026-12-23, before the switch: 237 of 63,655 rows at the 15 LSTs, 28 of 7,650 rows in the
35 night directories, and 105 of 33,450 rows at the nine, which their rebuild removes.

Every reader of the table drops a listed detection as it drops one of a cell the table omits: the regroup, the builds of step
8 (their per-detection record says "below the exact elevation floor"), the per-hour nights and the merge of step 12. The
coverage record names the list's sha256, so a list that is missing or changed refuses. An appended night, and one the audit
pass carries on, keeps its parent's list unchanged, and a grouping refuses a table without a list once the present one has it.

Content test: `deep_omission.splice_check` on deep_omission_splice.json, the stage's own last gate. Carried rows equal the
base table's and the parent's appended rows; the re-rated blocks are exactly the nine. The class `omission_floor` computes
the elevation of every listed row again.

Two tables are in use by design. Tier rule 3 of step 5 reads the pinned table of 2026-11-25
(`catalog_sublst.TIER_RULE3_KEEP_TABLE`, TR/deep_omission/deep_omission_20261125T045442Z.csv). The grouping drops the OMIT
cells of the re-rated table.

### Step 7. The regroup

    X3 catalog --tier sublst --stages group --group-mode regroup \
       --group-omission TR/deep_omission_sublst_B_switch/deep_omission.csv \
       --group-lst-dir <LST>=CAT/catalog_<SFX>     (all 24 LSTs) \
       --group-night-dir <LST>=<night directory>   (the present record's list, in its order, without the two nights below)

The night arguments are printed from the present record with the switch commit's code, never typed:

    EXOPIPE3_SITE=/lustre/gh/main/exopipe_ops/exopipe3_site.py python3 -c "
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    take, leave = GS.switch_nights(GS.regroup_present(GS.sublst_dir())[2])
    print(' '.join(f'--group-night-dir {L}={D}' for L, D in take)); print('left out:', leave)"

**The two nights left out** (the refactor chat, 2026-12-23): 23h 2026-12-08 and 2026-12-10
(`search_sublst.SWITCH_NIGHTS_LEFT_OUT`). Each was grouped from 4 of its 36 cells and judged by the older rules; together they
hold 5 detections, none of them served. The first audit judges them again (see "The first audit"). The regroup refuses them as
inputs, and names them in its record (`meta.nights_left_out`); every later grouping keeps the names until one takes them in.
Their directories stay where they are, and the re-rate's table keeps their old verdicts, which nothing reads until then. No
other step needs them.

Content test: the classes `grouping_table`, `grouping_state` and `stokes_link`, run by the stage, and the seven checks of
`grouping_stage.regroup_key_refusal`. The seventh is the below-floor list's: it must have been made for exactly the
directories named here, at the present limit, and their master_catalog.csv and frame_times.csv must have the sha256 they had
then. If one changed, run step 6 again. The replaced record is kept in _records/catalog/replaced/. The new record's
`meta.omission.sha256` must equal the sha256 of the splice table. The per-hour chain takes its table from that record, so
nothing else has to be pointed at the new table.

**The same-window step** (Gregg, 2026-12-25: "yes to all"; `lib/catalog/grouping.py`, THE SAME-WINDOW STEP). The regroup ends the
grouping of Stokes I with one more step. The design of 2026-10-26 lets a group hold one source per 10-minute window, so the bands
of one window that came apart in the identity step stay apart. Now two finished groups that hold the same window may join as well,
by the same test (probability of at least 0.85, at most 4 combined position errors apart), unless they hold two detections of one
image more than half a beam apart. It only joins whole groups, and identities do not change. Stokes V does not run it. Once a join
of this step has grown a group, the step also joins groups that share no window, when they now pass that same test. On the
detections measured for the pull request, 10-minute Stokes I has 32,072 groups without such joins and 31,992 with them; deep Stokes
I has 8,242 and 8,237.

- The saved Stokes I state changes its format, to `exopipe3-grouping-state-3`. Code with the step refuses to append to, or to audit
  from, a state made without it, and names the mode 'regroup'; code from before the step refuses the new state. This step 7 makes the
  10-minute state, the all-nights deep pass the deep one. From this step on no per-hour item may run code from before the step; the
  feeder's pinned commit moves with step 13. The Stokes V states keep their format.
- A night that the per-hour chain appends after the all-nights builds leaves every earlier group whole, and two groups join only
  through a new detection. So the groups can differ from those that one grouping of all nights would give, as they can without the
  step. The audit pass does not remove the difference: it appends the audited night and the later ones again, one after another. A
  regroup does.

After this step every night index is out of date (`index_superseded`). No night's page or serve step can place anything until
step 11.

### Step 8. Builds of all 24 LSTs

For each LST, one at a time: `X3 catalog --tier sublst --lsts <LST> --stages build,buildv --cores none`.

All 24 are needed, not only the nine: every builder_frozen.json names the decision table it was built on, and the per-hour
gate (I-G8) requires one table for all hours.

Two kinds of statistics are computed again from the rebuilt set of detections, and stay so by decision (2026-12-22): the
builder's rank and repeat statistics here, and the background densities of the grouping in step 7. Both describe the catalog as
a whole and change with any rebuild of all nights. The per-hour nights of step 11 read them frozen.

Content test: the stage's own classes; then, for each LST and build, builder_frozen.json names the splice table's sha256. For
the 15 LSTs not re-searched, compare the files before and after with
/fast/gh/claude_tmp/catcheck_20261217/rebuild_content_test.py: only builder_frozen.json, grouping_table.json, the rejected
record, logs and records may change. An LST where the regroup changed an identity, or one that holds a listed detection (step
6), will differ there. Report it with the identities; it is a finding, not an error of the step.

### Step 9. The table filter

For each LST: `X3 catalog --tier sublst --lsts <LST> --stages tablefilter --cores none`. A table_filter.csv from an earlier
run in one of the 15 kept directories is replaced; the driver of 2026-12-17 refuses there.

The page filter judges each detection by the same bright-parent table as the conformance, so it reads the noise values the
conformance recorded in the directory's own conform_table_noise.csv and recomputes none. The file's md5 must be the LST's
in `catalog_conform.REBUILD_NOISE_MD5` and, where the conformance's unit record names one, that one too. The stage refuses,
before it clears an earlier run's complete_parent/, without the file or for another md5. It also refuses when a (LST, band,
Stokes) of the catalog has no recorded value. The unit record names the file and its md5 (`table_noise_frozen_from`,
`table_noise_md5`).

Content test: /fast/gh/claude_tmp/catcheck_20261217/tf_content_test.py prints "TABLE-FILTER PASS: N rows for N
master_catalog.csv rows" for each LST. complete_parent's log ends with a "COMPLETE-PARENT-NOISE done" line that names the
record and its md5, then the "COMPLETE-PARENT-CLAMP done" line.

### Step 10. Pages from the frozen catalogs

For each LST, one at a time:

    X3 pages --tier sublst --lsts <LST> --sublst-catalog-frozen \
       --set "pages.SUBLST_PAGE_SHARDS={'I_sb': 3, 'V_sb': 1, 'I_wb': 1, 'V_wb': 1}"

Content test: /fast/gh/claude_tmp/tenmin_replace_20261217/replace_check.py prints "<LST> REPLACE-CONTENT PASS". After it, that
LST's staging under /fast/gh/main/phase3/sublst_pages/Run_SLST<hh>B (about 41 GB) may be cleared.

This step must end before step 11 begins. The frozen version holds no appended night, so between the two the per-hour page
runs lack the appended nights' detections. The cumulative that viewers see (Run_SLSTB) does not change until step 12.

### Step 11. The appended nights

    X3 catalog --tier sublst --incremental --resume --epochs <LST>_<date of a grouped night>
    X3 pages --tier sublst --epochs newest

The first command names one grouped night: the last entry of `meta.input_nights` in the new record. 23h 2026-12-08 and
2026-12-10 are grouped no longer; an item of either refuses (gate I-G11). The command never searches or groups again (its resume
point is `build`). It builds the owed night deltas of every hour and writes one index of views at the present grouping. The
second places those views.

Content test: the item's units end done or skipped-valid; hour_views.json names all 24 hours at the new grouping's sha1; the
number of appended detections in the placed page runs equals the number the grouping holds for the night directories of step
7.

### Step 12. The cumulative serve

The key of this step, `serve:sublst:replace`, is not entered yet; it enters on Gregg's answers, with the way back,
`serve:sublst:switch-to` (without it the configuration does not load), and with production's merge log as its one OPS file.
It fits the first and the third command below exactly, with no option added but `--dry-run`, `--cores`, `--work` or
`--workers`. The plain `X3 serve --tier sublst` builds and switches in one go and has no key.

Precondition: the switch commit holds PR #321, which v2 has since 2026-12-23 (merge 25c1fb17). Without it the page-index tests
of the serve step, folders_cover_catalogs and records_current, look for the 10-minute catalogs where only the deep tier has
them, so they fail on every 10-minute version. Content test, read-only on the served version, with the switch commit's code (all three lines must begin with "(True"):

    EXOPIPE3_SITE=/lustre/gh/main/exopipe_ops/exopipe3_site.py python3 -c "
    from exopipe.phase3.lib.serve import tests as T
    U = '/data07/gh/phase3/transients/Run_SLSTB'
    for t in (T.manifest_current, T.folders_cover_catalogs, T.records_current):
        print(t(U + '/page_index/manifest.json', run=U), t.__name__)"

    X3 serve --tier sublst --stages build,views,test
    X3 serve --tier sublst --stages carry,swap,page-index,start,hub,verify,retire --dry-run
    X3 serve --tier sublst --stages carry,swap,page-index,start,hub,verify,retire

The dry run compares the build
directory with what is served, so it says "not compared" until the first command has made the build. Read its report: it must
not say WOULD REFUSE, and its counts of rows and sources removed by the deep-omission rule go to Gregg before the third command
(R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS).

The merge leaves out the detections of the below-floor list (step 6). The LST runs' detection tables still hold them, while
no source does; an LST run where a source does was built before step 7, and the merge refuses it. After the merge, no table
of the build may name one, and the build keeps the list as deep_omission_floor.csv. The last act of the build is to compute
the exact elevation of every row of its master_catalog.csv again. One row below 25.0 deg, or one that cannot be judged,
refuses, and nothing is placed. On the 96,263 rows served on 2026-12-23 that takes 48 s and finds 340 below; the new version
must have none. Every hour's serve after the switch makes the same check. A build whose grouping has no list, as all before
the switch, is not checked.

The build also refuses (G35) when it holds a row of one of the two nights left out in step 7, and it keeps their detections in
nights_left_out.csv. The removals gate names both nights and these detections in its report, as "absent". They are not served
today, so nothing needs an approval; one that is served by then would be a lost row like any other.

The dry run lists every served detection and source that the new cumulative would lose, each with its reason and approval. A
served detection of the below-floor list is a loss for the cause "elevation" and needs its approval like any other. The
listed ones that are not served need none, and the report names each with its two elevations:
I1_06h_2025-01-02T02_27MHz_2565, I1_06h_2025-01-02T05_Red_8164 and the 28 of the appended nights. The removals gate runs
again before the pointer moves. An entry of tenmin_items_20261222.csv approves one named detection for one named cause, so a
listed detection lost for another cause refuses, and so does any detection outside the approvals.

A served source is followed by its detections, not by its name. It is kept when every detection of it that the new catalog
holds is on a source of the same page and band, and at least one is. It may have another name then: the report says so, and
an approval of its old name is reported as unused. It is lost when all its detections are gone, or when one stays in the
catalog but no source of that page and band holds it.

A source of a multiples page that keeps one detection leaves that page by rule (the refactor chat, 2026-12-22: a multiples
sample holds sources with two or more detections). The gate passes it only when all of these hold, and names each one with
its lost detections, the one left, its row on the main page and its label:

1. every detection it lost is approved for its own cause;
2. exactly one of its detections is left in the new catalog. Two or more that are no longer joined are a loss made by the
   grouping, and refuse under that name;
3. the main page shows the one left: a source of the same Stokes parameter and band holds it in the survivors file the page is
   built from, and the page's queue names that source. As a single detection it now meets tests that a multiple skips. If one
   of them removes it, that is a new loss: the gate refuses and names the detection, the test and its values;
4. if Gregg labeled the source real, probably-real or lean-real, the main page's row holds such a label. The gate reads the
   journals of the main and the multiples pages (judgements_I, judgements_V and their _multi). It does not read the two
   journals of the false-positive samples (judgements_fpsample_*); the rule for page losses, below, does. A label is stored
   under the name the row had when he gave it. If no row has that name now, it counts for the row that the carry below finds, by
   its detections or by its position: for each of them when several served rows are possible, for none when several new ones are.

The new version groups its detections by the design-B rule, which the served version does not. Served sources whose
detections meet the tests for singles under that rule disappear or keep fewer detections. Gregg accepted the rows removed so on
2026-12-25 (answer 5: "Fine. Again, I don't know why this is changing from our very carefully designed prior version"; asked
about 299 Stokes I and 167 Stokes V rows of the main pages beyond those already approved). Step 7 groups all detections at once,
while the served nights were grouped one after the other, so a detection can gain or lose its partners at an LST that was not
rebuilt too.

**The rule for page losses** (lib/serve/tenmin_page_losses.py). The gate approves a lost source and its queue entry, without an
entry of its own, when all of these hold:

1. every detection it lost has a named cause. Either the builder's own record names the test for single detections that removed
   it, with values on that test's side: S/N below 7 x the local noise ratio; size or fitted axis above 1.7 beams at S/N 7 to 8;
   S/N below 7 without promotion. Or it left the catalog by the exact 25 deg elevation, the envelope size limit, the row line, or
   the new search's refusal of that night and band. A detection approved by name for its own cause counts too (on the main pages
   needed for one source, J1950+1537, Stokes V, 41 MHz). The lost catalog row itself still needs its own approval;
2. no page row with a label real, probably-real or lean-real disappears, on the main or the multiples page. All journals are
   read, the false-positive samples' too. A label under an older name of a row counts for the row that the carry below finds, and
   for each when several are possible. The report names the real-type labels that find no row;
3. the loss is on the list Gregg accepted, the committed record (config/approvals/tenmin_page_losses_20261224.json, pinned in
   `serve.SUBLST_REMOVALS_RECORD`): the 412 Stokes I and 199 Stokes V page rows that disappear, each with its cause, and every
   detection that any page row loses, with its cause. A lost source of a multiples page must be named in the record too, with
   what becomes of it (the table below): it lists the 1,554 Stokes I and 269 Stokes V ones that met these conditions on that
   version (the refactor chat's rule, not part of his 611 rows). The sha256 of what is served must equal the record's, or the rule
   approves nothing.

**What is not on the list refuses**, whatever is approved source by source, and is named with its detections and causes. That
is a page row that disappears though the list has it stay, a page row that loses a detection the list does not have (the 1,215
and 122 rows that stay with fewer detections are recorded with each lost detection), one lost by another cause, and a source
that the record has on the new multiples page with all that is left of it and that is no longer there so. The builds made after
the Stokes V searches will differ from the version counted. The report then names each LST and Stokes whose rows differ, the
listed losses still pass, and the lines under BEYOND THE LIST are the question for Gregg. Only his word makes the list longer.
A loss approved by an entry or another rule is not counted. The list is of the version served on 2026-12-24: at each later
switch, a night's too, it no longer applies. Every lost catalog row and every lost source then needs its own approval. A page
row that stays with fewer detections is only named, but none of its losses passes so: a detection that left the catalog is a
lost catalog row, and one that a test took off the page makes its source a lost source. (On the version of 2026-12-24 the 3,135
detections that leave the main pages are 473 of the first kind and 2,662 of the second.) A real, probably-real or lean-real
label that finds no page row refuses the switch as well when any page row within one beam (of that row's band) disappears or
loses a detection, on the main or the multiples pages: the label may be that row's.

**What answer 5 does not cover.** The question named the page rows that disappear. These losses are in the record too, but are
not approved: put to Gregg on 2026-12-25 (question 6), waits for the answer.

- The rows of the main pages that stay with fewer detections: on the version of 2026-12-24, 1,215 Stokes I and 122 Stokes V rows,
  which lose 1,831 and 136 detections.
- The sources of the multiples pages of which nothing is left while their row of the main page stays: the classes "band gone"
  (80 and 1) and "others in the band" (2 and 0) of the table below.

The record says so under `waits`, with the ruling AWAITING-GREGG-ANSWER. Until the ID of his ruling (R-GREGG-...) stands there
instead, with the file's new sha256 in `serve.SUBLST_REMOVALS_RECORD`, the gate refuses every source and queue entry of these two
kinds that no entry and no earlier rule approves. On the version of 2026-12-24 these are 1,315 and 107 sources of the main pages (a
source here is a name in one band), on 1,107 and 105 of the rows, with 1,590 and 116 of the detections, and the 82 and 1 of the
multiples pages; the other 108 and 17 rows lose only what entries and earlier rules approve. A record made anew waits again.

The report gives the counts per Stokes and cause, and names each page row that disappears now but not in the record, or the
reverse, or by another cause.
It also names every labeled row that loses a detection. On the version of 2026-12-24 there are 71, all but 7 of which stay; 9 are
real, probably-real or lean-real, and all 9 stay: J0205+6449, J0409+4640, J0953+0755, J1315+1930, J1810+1743, J1937-0016,
J1942+1027, J2000+2049 and J2215+5135, all Stokes I.

Counts of the version of 2026-12-24: 412 Stokes I and 199 Stokes V rows of the main pages disappear. Named entries and earlier
rules approve 113 and 35, this rule 299 and 164. 1,215 and 122 rows stay with fewer detections (question 6, not approved); 2,616
and 519 detections leave the main pages.

**The counted version of 2026-12-24 can no longer be checked cleanly.** The gate reads the reason of each removal from the
present ledgers of the search, and the Stokes V cells of the nine LSTs are being searched again under the new size limits (step
V). As their ledgers are replaced, entries that name a cause fail on that version: on 2026-12-25 the failed entry checks rose
from 46 to 81 (the further ones concern 34 detections, all Stokes V), and at 16:22 UTC to 88 (74 detections and 14 sources).
This says nothing about the new builds. The gate is run again on them (rows 6 and 7 of "What remains"), and the Stokes V entries
whose reason changed are derived again then.

**Entries of 2026-12-25** (config/approvals/tenmin_answers_20261225.csv, pinned in `serve.SUBLST_REMOVALS_FILES`: a pin in the
catalog section would change what step 5 calls the same code). A detection can stay in the new catalog and still leave the page:
the new search measures its S/N again, and a single below 7 sigma is not shown. Three Stokes V sources leave so, approved by name
for that test alone (answer 7, "Yes"): J1906+1835 (14h, 55 MHz, S/N 7.13 to 6.77), J0400+7151 (19h, 59 MHz, 7.19 to 6.96) and
J1434-2358 (15h, 78 MHz, 7.08 to 6.94). If the builds made again remove one by another cause, its entry refuses and names it.
Three Stokes I detections near two pulsars leave by the pulsar rulings of 2026-09-28: J1303+3824 (15h Red, 2025-04-12, S/N 11.20,
and 2025-04-14, S/N 10.55) and J0857+3354 (14h 27 MHz, 2025-05-05, S/N 11.18). So do five Stokes I detections of the catalog
that no main page shows: J1304+3832 (15h 23 MHz, 2025-05-07, S/N 8.13), J0056+5104 (23h Red, 2025-08-26, 10.51), J0057+5102
(23h 27 MHz, 2025-09-01, 9.19), J1342+2821 (16h 23 MHz, 2025-04-12, 7.05) and J1752+2348 (21h Red, 2025-09-03, 7.30). Each was
checked against both rulings. The configuration gives the measured values.

**What the multiples pages hold.** Until now the serving put a source in the multiples section when its catalog row counted two
or more detections. That row comes from one LST run: the merge keeps, for each source and band, the row with the largest S/N,
with the count of that run alone. A source seen once in each of two LSTs was therefore missing. 19 Stokes I names are missing so
on the page served today, and none in Stokes V. The build now counts again after the merge, over the members of all LSTs
(`sublst_build.recount`), and its content test compares the two. It also follows the one multiples rule (Gregg 2026-10-26, a
probability of at least 0.85; 2026-10-27, "include the full list of multiples that went through the second chain (no
sigma-stack)"): the section holds every source that the grouping flags as a multiple, as on the deep pages, also when its
detections are in different bands or under different names of one group, and of whose group at least two 10-minute windows are
still on the main page. The second condition is a decision of the refactor chat (2026-12-25): the grouping sets its flag before
the tests that act on the grouped catalog, and of a group with one window left there is nothing to compare. Such a source stays
on the main page only. Two fits in one image are one window, so they are no multiple either. On the version of 2026-12-24 the
multiples pages hold 10,884 Stokes I and 515 Stokes V names; 6,680 and 545 are served today. Left out are 330 and 8 flagged names
with one window left, and 13 and 16 names with two fits in one image.

**Not approved: the gate refuses these until they are decided.**

- The multiples pages. Gregg's question named the rows of the main pages only. On the version of 2026-12-24 the gate refuses 607
  Stokes I and 85 Stokes V sources of the served multiples pages (a source here is a name in one band; 515 and 79 page rows). For
  every one, each detection that left was removed by a named test, and the main page shows the others:
  - 575 and 79 are grouping losses, which the refactor chat ruled refused (2026-12-22): two or more detections are on the main
    page in different sources, and the new multiples page lacks at least one of them. The new grouping does not join them, by
    the rule approved on 2026-10-26. For no pair does the test between the two groups pass: the probability is below 0.85 (214 and
    23), or the groups lie more than 4 combined position errors apart (289 and 21), or both hold a detection of the same
    10-minute window, of which the grouping allows one per source (72 and 35).
  - 32 and 6 had one detection in their band and lost none. They were on the page because their name had two or more in
    another band.

  One more Stokes V source is refused, by its entry and not by this rule: J0854+5926 at 69 MHz, two fits of one image that are
  now two sources. Gregg's page of the sources that split (tenmin_multiples_that_split_20261225.html) has it: 693 sources, 607
  and 86. Its entry of 2026-12-25 is for the size limits (config/approvals/tenmin_v_size_limits_20261225.csv), and on the counted
  version both its detections (V1_14h_2025-05-03T05_69MHz_0068 and _0069) are still in the catalog, so the gate reports "REASON
  NOT 'envelope': no served member lost". The entry can pass only if the new Stokes V search removes both by the size limit.

  A source that lost detections to a test passes by the rule when the new multiples page shows every one of the others, also
  under several names (277 and 12; the refactor chat 2026-12-25). So does a source of which only fits of one image are left, in one
  source of the main page (10 and 14). Gregg's definition of 2026-09-05 (R-ASSOCIATION-RADIUS-QUADRATURE): "multi-epoch just means
  multiple detections along the time axis"; two fits of one image are one time. For these 24 the served name had detections of one
  10-minute window only, and none is lost. 12 of the grouping losses (3 and 9) also had one image only, but their two fits are now two
  sources of the main page; they stay refused.

  What becomes of the 1,554 and 269 sources that meet the rule's conditions (`Losses.leaves_as`; the record gives each its
  class). The rule approves them, except the two classes marked "question 6": put to Gregg on 2026-12-25 (question 6), waits for
  the answer. A page row can be in several lines, with different bands. Gregg's question was about the rows of the main pages;
  the list for him is
  /lustre/gh/main/phase3/refactor_analysis/grouping_20261026/lost_sources_20261222/tenmin_multiples_that_leave_by_accepted_removals_20261225.html

  | Class in the record | What becomes of the source | Stokes I sources (page rows) | Stokes V sources (page rows) |
  |---|---|---|---|
  | row gone | every detection was removed; its row of the main page, one of the 412 and 199, is gone too | 290 (275) | 156 (155) |
  | band gone (question 6) | every detection was removed; its row of the main page stays in other bands | 80 (75) | 1 (1) |
  | one window left | one 10-minute window is left on the main page, tests or limits removed the others | 251 (243) | 69 (69) |
  | other name | the new multiples page shows all that is left, under one other name | 614 (549) | 17 (15) |
  | several names | the same, under several names | 277 (237) | 12 (12) |
  | same name | the same, under the same name | 30 (24) | 0 |
  | one image | it lost nothing: two fits of one image, one source of the main page | 10 (10) | 14 (14) |
  | others in the band (question 6) | every detection was removed; the main page's row keeps another one in this band | 2 (2) | 0 |
  | all | | 1,554 (1,347) | 269 (266) |

  20 of them, in 8 page rows, all Stokes I, belong to a row labeled real, probably-real or lean-real: J0205+6449, J0409+4640,
  J0953+0755, J1315+1930, J1810+1743, J1937-0016, J1942+1027 and J2215+5135. The new multiples page shows all that is left of
  each. When the list has a source on the new multiples page (other name, several names, same name) and it is not there, the gate
  refuses it.

**A new record** is needed when a build was made again, and when the served version changed. After the first command of this step
(or in scratch, before the promotion: "What remains", row 7):

    EXOPIPE3_SITE=/lustre/gh/main/exopipe_ops/exopipe3_site.py python3 -m exopipe.phase3.lib.serve.tenmin_page_losses \
       TR/Run_SLSTB.build <out.json>

It prints the report with every difference from the committed record and writes the new one; it changes nothing else. Explain each
row that differs, commit the file with its sha256, then do the dry run.

Why the three Stokes V sources fell below 7 sigma:

Two of them moved because the noise in their denominator did, one because its peak did. The S/N is the fitted peak over the
local noise. J1906+1835 has the same fitted peak (1.037 Jy/beam) and a noise of 145 and then 153 mJy/beam; J1434-2358 the
same peak (1.219 Jy/beam) and 172 and then 176 mJy/beam. J0400+7151's noise did not change (280 mJy/beam both times). Its
fitted peak fell from 2.011 to 1.953 Jy/beam, because the old mask had cut through the box its peak is fitted in (77 of 169
pixels, the nearest one pixel from the peak). The new value comes from the whole source.

The common cause is the 25-degree elevation mask of the Stokes V search. 66 served cells (14h, 15h, 19h and 23h, all bands
but 14h 18 MHz, 14h Green, 15h Green, 19h 18 MHz, 23h 82 MHz and 23h Blue) were searched on 2026-10-09 to 10-12, when that
mask was drawn around the image center. Since 2026-10-13 it is drawn around the zenith at the window's own time, so near the
edge it covers other pixels of the ring in which the local noise is measured, and of the fitting box. The two searches read
identical residual frames. The new search found 3,106 Stokes V rows of these 66 cells again. The change touches the ring of
372: 344 of them have another S/N, their noise changed by factors of 0.95 to 1.07, up in 180 and down in 162. The other 2,734
have the same S/N, and so have all 5,585 rows of the other 96 cells, which were searched with the present mask.

Gregg's labels are carried to the new rows when the build is placed, before the gate runs. A label is stored under the name the
row had when he gave it. If the served page has no row of that name any more, the label is placed in this order:

1. **By its detections.** An earlier served version, still on disk, has a page row of the label's name at exactly its stored
   position: the label was given on the detections of that row. It goes to the page row that holds most of them; two rows that
   hold equally many make it ambiguous.
2. **By its position**, when no earlier version has that row or no page row holds any of its detections. The stored position is a
   copy of the row's own coordinate, not a second measurement. So a page row at exactly that position is the label's row.
   Otherwise it is a page row with a band row within 4 standard deviations (the grouping's own limit) that passes one of two
   tests (the refactor chat's decision of 2026-12-25): an unrelated row would lie at its offset by chance with a probability of
   at most 0.003 (`serve.LABEL_CHANCE_MAX`), or the probability of being one source is at least 0.97. The second was the only
   test before; where catalog rows are dense, as at 23 MHz, even a label at zero offset did not reach it. The label takes the
   position error of the row it is compared with. The nearest page row always counts as a candidate when any row passes, and
   two rows make it ambiguous.

Of two labels of one row the later one is carried. carry_report.csv beside each journal gives for each such label the row, how
many of its detections the row holds, the separation, the percentile, the probability of one source and that of a chance
coincidence. For one placed by its position the outcome says by what: "same coordinate", "chance", "one source", or "chance and
one source". A label that finds no page row, or more than one, is listed there and not carried.

The step refuses before anything is placed when a real, probably-real or lean-real label reaches no row of the new version or
is ambiguous. The refusal names the label's row, each detection of that row with the reason it left (its night is excluded, an
approved removal and its ruling, a removal without approval, or the test that keeps it off the pages) and the two ways out, on
Gregg's word: retract the label, or label the page row it belongs to on the served page and then retract the old one. The page
has no button to retract; a retraction is one line appended to the journal, and the refusal gives its form. Then run the step
again.

A label he gives between the carry and the gate makes condition 4 refuse: run the step again. One he gives after the gate is
looked up by the switch itself, under the locks of the journals and before it moves the pointer. If such a real-type label
reaches no row, the switch refuses with the same text, the served page stays as it is and the build goes back to its place.

Content test: the gate prints 0 unapproved losses. `real_unmatched` is 0 for each journal in the swap unit's record
(`journal_carry`) and in the switch unit's note on the journal lines. An approval whose detection is still served is reported;
the refactor chat gets that list. Then the stages test, verify and hub of the serve step.

### Step 13. Restart the feeder

The refactor chat, 2026-12-22: "under the STOP file, after the promotion, restart feed_backlog_d.py on <switch tree>
<switch commit> 4; remove 21h and 23h from hold_lsts.txt; remove STOP". The feeder running on 2026-12-22 is
feed_backlog_e.py; restart the script that is current. In this order:

1. End the old feeder by its exact pid (JOBS/feed.pid), after checking /proc/<pid>/comm and its command line.
2. Check that retry_list.txt holds no active line (step 1).
3. Start the feeder on the switch tree and commit with K = 4; it waits at the STOP file.
4. Remove 21h and 23h from hold_lsts.txt.
5. Submit 23h 2026-12-09, 12-11 and 12-12 as new jobs. The feeder takes a night with an earlier job as submitted, so it will
   not do it: `X3 run submit --chain epoch --items 23h_2026-12-11 --nodes lwacalim07:1 --code <switch commit> --name
   epoch_23h_2026-12-11`. Do not submit 23h 2026-12-08 or 12-10; they wait for the first audit, and their catalog step
   refuses.
6. `rm JOBS/STOP`.

Content test: the first new item ends done. Its search record names the envelope rule for one of the nine, and its grouping
record's `meta.omission` table begins with the splice table's rows.

### Step 14. Audit and close

    X3 search --tier sublst --stages promote-audit --out <scratch audit dir>

It reads every quarantined file again in the background and compares it with its md5 before the move (class
`switch_promotion_audit`).

The switch is complete when all of these hold, each quoted in the ledger:

- the audit passes;
- the nine placing records are done (or, for an LST built by the fallback, its `staged_rebuild` comparison passed);
- the splice check and the new grouping record name the same table sha256, and the served version holds that table's
  below-floor list; its finished build had 0 rows below 25.0 deg;
- the grouping record names 23h 2026-12-08 and 2026-12-10 as left out, and the gate's report names them as absent;
- all 24 LSTs' frozen records name that table;
- the serve gate printed 0 unapproved losses;
- a random sample of the 98 approved detections is absent from Run_SLSTB, and the 15 other LSTs' served detections are
  unchanged except for the losses the gate listed.

Then one commit removes the applied Run_SLSTB entries from the approvals files. They name detections that are no longer
served, and the gate refuses such entries at the next serve. The same commit sets `serve.SUBLST_REMOVALS_RECORD` to None. The quarantine Run is kept; removing it later is a separate
decision.

## The 15 LSTs not rebuilt

The accepted design of 2026-12-19 (ledger REVIEW-20261219-V2-EXACT-ELEVATION-DESIGN-ROUTE-C-ACCEPTED) says: every LST is run
again, `catalog --tier sublst --from tier-rules`, together with this switch. The code and this procedure renew only the
nine. For the other 15 (00h to 12h, 17h, 22h) the switch does one half of the ruling, which is to take out what is below 25.0
deg. The other half is still owed: rows that the older floor removed although their exact elevation is 25.0 deg or more.
There are 1,805 of them among the 78,424 rows it removed there:

| 00h | 01h | 02h | 03h | 04h | 05h | 06h | 07h | 08h | 09h | 10h | 11h | 12h | 17h | 22h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 35 | 54 | 45 | 85 | 107 | 51 | 202 | 268 | 151 | 129 | 150 | 91 | 154 | 84 | 199 |

They are counted at the floor itself. How many the later stages keep is not known. The refactor chat decided on 2026-12-23
that this is a separate step after the switch: `--from tier-rules` to `tablefilter` for each of the 15, about 48 h of stage
time by the recorded times. It ends as the switch does, with a new decision table and its below-floor list, one regroup and
the builds. For the nine, step 5 admits theirs again (597 rows of 36,757).

## The first audit

The first audit comes after the switch, by a separate pull request (the refactor chat, 2026-12-23). As built, the audit
(PR #307) starts from the grouping as it was before the first audited night, and the switch rebuilds catalogs that this
grouping was made of. The pull request lets the first audit start from a new grouping, made of the all-nights catalogs of that
day and the nights before the first audited one. No check is relaxed. Until then:

- the 31 appended nights that were judged with the formula floor keep their verdicts. What the formula removed stays removed,
  231 rows with an exact elevation of 25.0 deg or more among it. What it kept below 25.0 deg is out already, by the
  below-floor list;
- 23h 2026-12-08 and 2026-12-10 are not on the pages.

The below-floor list is made once at the switch and once more by that pull request, because the audit changes the night
directories it is made of.

The same-window step adds a condition for that pull request. The regroup of step 7 makes a grouping in the new format, but an audit
that reaches back to a night appended before the regroup starts from the grouping saved before that night, which has the old format.
It still refuses, with the word 'regroup', and another regroup does not help it. Starting the first audit from a new grouping, as
above, removes the cause, because that grouping is made with the step.

## Interruption and return

- Before step 4: remove the STOP file and restart the old feeder. Nothing has changed.
- During step 4: run the same command again. A cell is always in one of three states (production, quarantined, promoted), and
  any other combination refuses. A move whose manifest row was not yet written gets its row. Only part A can ask for a look by
  hand, because its copy is made under a temporary name beside the link (.<name>.switch_copy). A copy stopped halfway: the next
  run refuses and names it; move it aside and run the command again. A stop in the instant when the link of a directory
  (.<name>.switch_link) makes room for its copy: the next run renames the link back and refuses in the same way. A link left
  under a temporary name by a stop inside one link change (.<name>.switch.<process id>.tmp) is removed by the next run.
- During step 5: run the same command again. The copy is made under the journal and the three directories are renamed into
  place when all are complete, the catalog last. The next run reads what is there again, writes what is missing, and refuses a
  file it did not write. Going back: CATQ holds the earlier directories.
- During steps 6 to 11: run the same command again; every stage resumes from its records. The served cumulative is untouched.
- Going back after step 4 is not automated. The manifests (manifest_cells.csv, manifest_catalog.csv, manifest_links.csv,
  manifest_records.csv, manifest_nights_aside.csv) hold every old and new path. A return needs the refactor chat's decision
  and a reviewed script.
- During step 12: the build, views and test change nothing that is served. The switch moves the served directory into
  Run_SLSTB.versions and then makes the link. A stop between the two leaves no /data07/gh/phase3/transients/Run_SLSTB: run
  the third command's `X3 serve` again before anything else, and start no page server of it meanwhile (a start makes the
  labels directory, and with it the path). The serve moves the directory, with its labels, back first.
- After step 12: `Run_SLSTB.versions` keeps the earlier cumulative version, and the way back is one command, which the third
  command prints with the version's name:
  `X3 serve --tier sublst --switch-to <version>` (first with `--dry-run`). It carries back the labels given since on the pages
  of the later versions. The regrouping gave some sources another page id, and some ids another source, so each label goes to
  the page row that shows its source: the row that holds the same detections, else the one at the label's position. A label
  that reaches no row, or several, shows on none and is named in the unit's record. If it is a real-type label (real,
  probably-real, lean-real) the command refuses before it writes anything, and names it with the way out. It refuses the same
  way when two pages with different labels, a real-type one among them, are one page row of the earlier version. It also
  refuses when a version served in between is no longer on disk. A label that lands on a row more than 5 arcmin from the page
  it was given on is named in the unit's record with both positions and the detections the two pages share: look at each of
  them on the restored pages. After the way back, start no cumulative build until the cause is settled: the next one serves
  the new state again.

## Readers of the replaced cells

These read search_B or the catalogs of the nine and see the new generation from step 4 or 5 on: the night pages
(lib/pages/night.py), the removals gate (lib/serve/tenmin_removals.py: search rows and each cell's search floor), photometry
(`TIER_TENMIN_SEARCH`, config/steps/photometry.py) and the per-hour search and catalog items. Photometry already made for a
source that disappears stays on disk and is no longer linked. The legacy launcher (step 2) must not run again on these cells.

## Decisions left to the refactor chat

1. Whether to skip step 10. `pages --epochs newest` renders every view itself when the frozen builds changed, so step 11 alone
   may place all 24 hours. That could save up to about 14 h and avoid the interval without appended nights. It has never been
   run at that size.
2. Whether step 13 may run before step 12. New nights then reach the per-hour pages while the cumulative is still the old one.
   Per-hour serve steps end not-allowed today in any case.
3. Whether 13h runs with more workers if the fallback of step 5 is needed for it. That would save about 5 h (estimate), but
   the settings would then differ from the staged build's.

## After step 12

Small changes held back until step 12 is done. The second and third are in a module that the catalog stages record, so a change
before that would void the staged builds of step 5 (condition "Code"). The first is not in such a module. It waits with them, so that
no code changes for a message alone while the switch runs.

1. `lib/catalog/incremental_sublst.py`, the refusal of a night whose grouping run did not end: give the reason before the long
   paths, so that the one line an audit prints on the screen shows the word 'regroup'.
2. `lib/catalog/grouping.py`, the docstring of the same-window step: say that groups without a shared window join as well once a join
   of the step has grown one of them.
3. `lib/catalog/grouping.py`, the refusal of a state made with the other setting: for the deep tier, name the one production command
   that makes the state anew, `catalog:deep:rejudge`, an all-nights pass with a new state. The mode 'regroup' that the text names
   has no allowed production command there.
