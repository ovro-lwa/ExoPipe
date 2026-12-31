# Switching on the driver for new hours

Everything below is off in the code. The driver (`exopipe3 drive loop`) then takes each hour that the array has recorded, runs
Phase 1 on the GPUs, Phase 2 and the Phase 3 chain, and sends the hour's email. The rules are in `exopipe/phase3/core/new_hours.py`
(which hours), `core/calibrations.py` (calibrations) and `core/front.py` (Phase 1 and 2).

## Before the first night

| | What | Who |
|---|---|---|
| 1 | The versions of the GPU engine are signed off: `engine_settings.py`, `front.ENGINE_FLAGS`. Without it every hour is refused. | PI |
| 2 | Slurm: `scontrol update nodename=lwacalim00,lwacalim05 state=resume`. lwacalim00 is the only GPU node without a data recorder; without it there are no calibration runs, and no hour starts. | administrator |
| 3 | The driver runs as user `pipeline` (Gregg 2026-12-30), from a checkout that this user owns: git refuses a tree of another user, and then no product could name its version. It writes the Phase 1 and Phase 2 roots and `/fast/pipeline` on every node, which are its own, and `front.JUPITER_ROOT`, `runner.JOBS_ROOT` (the driver's records too), `front.CAL_ROOT`, `front.CAL_RECORDS` and the file `driver.CUBES_LIST`, which need an access rule (`setfacl`). Before the first LST goes on into Phase 3 (`core/new_coadds.py`): the folders of Phase 3. (git answers in the site file's `LEGACY_CODE_ROOTS`, which belong to `gh`, because v2 names them to it.) | refactor chat, administrator |
| 4 | The key `front:epoch` is entered in `paths.PRODUCTION_WRITES_ALLOWED` with `_FRONT_ROOTS`, in a commit of its own. Without it the images go to the test folders and Phase 3 refuses them. | PI |
| 5 | The other keys of the chain, as far as wanted: a step without its key ends as 'not-allowed', and the chain goes on. `archive:epoch` opens the archive. | PI |
| 6 | The site file gets the lines below. | refactor chat |
| 7 | The production imaging of new nights is stopped in the night in which v2 starts by itself (Gregg 2026-12-30: "Yes"), or both write a run for the same hour. | who runs it today |
| 8 | Which hours count as night: those of which at least 60 % lie within the Sun limits of Phase 1 (`front.RAW_DARK_SHARE`). Decided (Gregg 2026-12-30: "Fine"). Worst case: of the sets that remain up to 40 % may be missing, so an hour can be made of 36 % of its sets. | - |
| 9 | The order: the design (section 5.3) runs the newest hours first. Hours that are read from the recorders' folder now go in the order in which their raw data are deleted, ahead of those of the archive (newest first, as designed): with the newest first, a night that had waited for its calibration lost subbands. | PI, to know |
| 10 | The two files of the X-Y phase and leakage correction are installed: `engine_settings.XY_CURVE_FILE` (`/lustre/pipeline/calibration/xy_leakage_curve_array-frame-6.npz`, a curve with a checksum of `engine_settings.XY_CURVES`) and `<front.CAL_ROOT>/xy_antenna_pattern.npz`, readable for user `pipeline`. Without either the driver chooses no night's tables, and the hours wait. | calibration chat |

Site file:

```python
NODE_POOLS['calibration'] = [('lwacalim00', 1)]
NODE_POOLS['phase1_gpu'] = [('lwacalim02', 2), ('lwacalim04', 1), ('lwacalim05', 2), ('lwacalim06', 2)]     # jobs at a time
NODE_POOLS['phase2'] = [('lwacalim09', 1), ('lwacalim10', 1)]          # nodes of the stages without a GPU
GPU_PCI_BUS = {'lwacalim00': {0: '00000000:81:00.0', 1: '00000000:C1:00.0'}}
GPU_PCI_BUS.update({f'lwacalim0{i}': {0: '00000000:01:00.0', 1: '00000000:21:00.0'} for i in (2, 5, 6)})
GPU_PCI_BUS['lwacalim04'] = {1: '00000000:21:00.0'}
GPU_LOCKS['lwacalim00'] = {g: [f'/fast/gh/main/phase3/.sublst_refine_gpu{g}.lock'] for g in (0, 1)}       # the other nodes have theirs
```

GPU 0 of lwacalim04 is left out: a program of another user has held 12 of its 16 GB since the middle of December. The two lock files of
lwacalim00 must exist (`touch`, once): a GPU job does not make them under a production root. The driver refuses to start when a node of the
two GPU pools has no lock named, or more jobs at a time than GPUs.

GPU 1 of lwacalim00 failed on 2026-12-13 and answers again since (seen on 2026-12-29). On a node that shows fewer GPUs than the site
file names every GPU job ends in an error: if it fails again, take its entry out.

Settings file, given to the driver as `--config <absolute path>` (one `section.KEY = value` per line). Only `driver.*` and `front.*`
belong in it: the driver keeps such a file from the steps of the chain, which refuse every setting that names a path.

```
driver.PARTITIONS = {'night': 'general', 'backlog': 'lowprio'}
front.ENABLED = True
front.PHASE1_ROUTE = 'gpu'
front.CPU_POOL = 'phase2'
front.ENGINE_FLAGS = ('--gsi', '<checkout>', '--ttcalx', '<checkout>')
front.CAL_RECORDS = '<folder of the calibration records>'
front.CAL_CODE = '<checkout of the calibration program>'
front.CAL_ROOT = '<its folder>'
front.RAW_FIRST_NIGHT = '<YYYY-MM-DD, UT>'
driver.CUBES_LIST = '/lustre/gh/main/exopipe_ops/snapshot_batch/new_hours_v2.txt'
```

`driver.PARTITIONS` names Slurm's partitions of today for the two tiers; without that line the driver submits nothing, the daily jobs
(`driver.PERIODIC`) neither. `driver.FIRST_NIGHT` (hours whose Phase 2 another program made) stays None.

## Where an hour stops until its LST has new co-adds

An hour made by v2's Phase 1 stops after Phase 2 (Gregg 2026-12-30: 10 to 20 hours of each LST first, then its new co-adds, then the rest
of Phase 3, and from then on every hour end to end). It waits without a node, and `exopipe3 drive status` says per LST how many hours
wait and of which nights. It goes on when `driver.NEW_COADDS_READY` (`/lustre/gh/main/phase3/new_coadds_ready`) holds `<LST>.json`, which
the installation of the co-adds writes last. The file names every cell of the LST, with its co-add or with the reason why it has none
(`exopipe/phase3/core/new_coadds.py` has the form); a file that leaves one out, and a missing folder, give an ALARM line, and the hours
go on waiting. Make the folder before the switch. A trial that is to run the chain on the
installed co-adds sets `driver.NEW_COADDS_READY = None`.

The hour's email comes at the end of Phase 3, so weeks later for such an hour. When its wait begins, two small jobs make its Phase 2 report
(`exopipe3 notify --before-phase3`). It is written to `<notify.OUT_ROOT>/notify/` and sent only when `notify.SEND_BEFORE_PHASE3` is True.

## What an hour then does not get

The 10-minute steps need the hour's 10-second cubes, which the Snapshot fleet makes outside v2, about 5.5 h after it has taken the hour.
With `driver.CUBES_LIST` the driver asks the fleet for them once Phase 2 is done and the LST has its new co-adds (the cubes are aligned to
them), runs the steps before them (the one-hour search,
photometry, catalog and forced photometry), and goes on when the cubes are there (`exopipe/phase3/core/cubes.py`). The one-hour pages, the
serve steps and the archive push come after the 10-minute steps in the chain, so they wait, too. An alarm comes after 24 h; after 30 days the
10-minute steps refuse the hour, and `drive retry` runs what is left later. Without that line they refuse every new hour, and they refuse an
hour of the trial, whose folders the fleet does not read. Subbands that `drive retry` adds to an hour after its cubes were made stay without
10-minute images: the fleet makes them once per hour.

The 10-second steps have no key. The email is held until every deep and 10-minute step has its key.

## Raw data that are deleted before they are read

The recorders' folder of a UTC hour was deleted 24 h 20 min after that hour began (seen on 2026-12-29). The driver counts on it for 24 h,
so 20 min are left for the jobs that are reading.

- An hour that has not started, and that the GPUs cannot read in time, is refused with an alarm. `drive retry` then runs it from
  `/lustre/pipeline/night-time/averaged`, if its averaged sets are there; else it is lost to v2.
- An hour under way loses the subbands that are not read by then: each is refused, and the hour goes on with the others. One alarm comes when
  the rest cannot be read in time or 2 h are left, another when the hour goes on without some of its subbands, whatever the reason.
- `drive retry` of a new hour that has finished, or that waits for its 10-second cubes or its LST's new co-adds, runs its refused subbands again, then the wideband
  step, Phase 2 and the Phase 3 chain, as long as their raw data are there. It does so also when only a step of the chain had failed.
  Nothing is retried by itself.
- The limit: once one subband is done, the hour keeps the folder from which it was read. When that was the recorders' folder, the refused
  subbands can be run again only until it is deleted, even if the archive has their averaged sets, and the hour must have finished, or have
  reached its wait for the new co-adds or the cubes, before. An hour that waits for its new co-adds finishes long after that: retry its
  refused subbands while it waits. While no subband is done, a retry takes whichever folder has the data.

## Slurm: who displaces whom

- Jobs in 'solar' (priority 2, on lwacalim05 to 09) displace those in 'general' on these nodes. Slurm stops the job, puts it back into the
  queue under its own number, and starts it again; the driver neither submits it anew nor counts a failure. A GPU job then begins
  from its start, so up to half an hour of work is lost, which matters for an hour whose raw data are about to be deleted.
- Jobs in 'general' (our night hours) displace those in 'lowprio' of every user, and also our backlog hours and daily jobs.
- A GPU job that waits for a node that goes down or is drained is sent to another. Phase 2's copy waits for its node, where its files are.
- At most 6 jobs that use Lustre heavily run at once (`driver.LICENSE_LIMITS`). Only the driver's own jobs are counted, not other programs',
  and not its GPU and calibration jobs.

## Order

1. By hand, one hour of the last night: the settings without `front.RAW_FIRST_NIGHT`; `drive add --tier night --epochs <LST>_<date>`, then
   `drive loop --nodes deep` in a terminal. (`--nodes` names the pool of the Phase 3 nodes: without it, or `driver.NODE_POOL`, the hour ends
   Phase 2 and then waits with "no nodes". Without `--tier night` it is a backlog hour in 'lowprio', which any job in 'general' displaces.)
   Compare its images with the production's of the same hour. `drive loop` also starts the daily jobs. For the trial, switch them off in the settings:

   ```
   driver.PERIODIC[tess-orbits][every_h] = 0
   driver.PERIODIC[serve-retire-sublst][every_h] = 0
   driver.PERIODIC[serve-retire-deep][every_h] = 0
   ```

   The first fetches a table from the web and replaces `tess/TESS_orbit_times.csv` in the operations folder; no key guards it. The other two
   delete superseded versions of review pages; the write guard refuses them today, so each would end with an alarm every day.
2. `drive tick --dry-run --nodes deep` with all settings: it names the hours it would take, and says why a real start would be refused.
3. The launcher: `deploy/cron/exopipe3-drive-keep.sh` in the crontab of the driver's user on one node, every 5 min; or, by an
   administrator, `deploy/systemd/exopipe3-drive.service`. Fill in `deploy/systemd/exopipe3-drive.env.example` for either. For cron, copy the
   script, its settings and the program of `ALERT_CMD` to the node's own disk, so that an alarm can leave when Lustre hangs.
4. `front.RAW_FIRST_NIGHT` = the coming night.
5. Alarms: `<driver root>/alarms.log`; set `driver.ALARM_CMD` to have each line sent, and `ALERT_CMD` for those of the launcher.

## Switching off

With the launcher in cron: `touch <driver root>/STOP`, then SIGTERM to the process that `<driver root>/LOCK` names. Only that launcher reads
STOP: with systemd it is `systemctl stop exopipe3-drive`, and a driver started by hand needs the SIGTERM alone. The Slurm jobs go on to their
end (`scancel` stops them). To keep the driver and take no new hours: `front.RAW_FIRST_NIGHT = None`, and restart it.

## What it deletes

Phase 2's folder on the node's own disk, after the copy on Lustre has been checked file by file; the engine's working files; and once a
day the superseded versions of the review pages (`serve --stages retire --retire-apply`, `driver.PERIODIC`): the write guard refuses that
today, and it begins once production writes are opened for it. No raw data, no archived file.
