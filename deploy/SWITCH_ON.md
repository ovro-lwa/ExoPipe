# Switching on the driver for new hours

Everything below is off in the code. The driver (`exopipe3 drive loop`) then takes each hour that the array has recorded, runs
Phase 1 on the GPUs, Phase 2 and the Phase 3 chain, and sends the hour's email. The rules are in `exopipe/phase3/core/new_hours.py`
(which hours), `core/calibrations.py` (calibrations) and `core/front.py` (Phase 1 and 2).

## Before the first night

| | What | Who |
|---|---|---|
| 1 | The versions of the GPU engine are signed off: `engine_settings.py`, `front.ENGINE_FLAGS`. Without it every hour is refused. | PI |
| 2 | Slurm: `scontrol update nodename=lwacalim00,lwacalim05 state=resume`. lwacalim00 is the only GPU node without a data recorder; without it there are no calibration runs, and no hour starts. | administrator |
| 3 | One user can write everywhere. Shortest: the driver runs as `gh`, and `setfacl -m u:gh:rwx,d:u:gh:rwx /lustre/pipeline/exopipe/phase1`, as phase2 and phase3 have it. | PI, administrator |
| 4 | The key `front:epoch` is entered in `paths.PRODUCTION_WRITES_ALLOWED` with `_FRONT_ROOTS`, in a commit of its own. Without it the images go to the test folders and Phase 3 refuses them. | PI |
| 5 | The other keys of the chain, as far as wanted: a step without its key ends as 'not-allowed', and the chain goes on. `archive:epoch` opens the archive. | PI |
| 6 | The site file gets the lines below. | refactor chat |
| 7 | The production imaging of new nights is stopped, or both write a run for the same hour. | PI |

Site file:

```python
NODE_POOLS['calibration'] = [('lwacalim00', 1)]
NODE_POOLS['phase1_gpu'] = [('lwacalim02', 2), ('lwacalim04', 2), ('lwacalim05', 2), ('lwacalim06', 2)]     # jobs at a time
NODE_POOLS['phase2'] = [('lwacalim09', 1), ('lwacalim10', 1)]          # nodes of the stages without a GPU
GPU_PCI_BUS = {'lwacalim00': {0: '00000000:81:00.0'}}                  # its GPU 1 failed on 2026-12-13
GPU_PCI_BUS.update({f'lwacalim0{i}': {0: '00000000:01:00.0', 1: '00000000:21:00.0'} for i in (2, 4, 5, 6)})
```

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
```

`driver.PARTITIONS` names Slurm's partitions of today for the two tiers; without that line the driver submits nothing, the daily jobs
(`driver.PERIODIC`) neither. `driver.FIRST_NIGHT` (hours whose Phase 2 another program made) stays None.

## What an hour then does not get

The 10-minute images need the hour's 10-second cubes, which the Snapshot fleet makes outside v2: until they exist, the 10-minute
steps refuse the hour's cells (`drive retry` runs them later). The 10-second steps have no key. The email is held until every deep and
10-minute step has its key. An hour that no GPU could read within a day is refused with an alarm; its data are lost to v2 unless their
averaged sets are in `/lustre/pipeline/night-time/averaged`.

## Order

1. By hand, one hour of the last night: the settings without `front.RAW_FIRST_NIGHT`; `drive add --epochs <LST>_<date>`, then
   `drive loop` in a terminal. Compare its images with the production's of the same hour.
2. `drive tick --dry-run` with all settings: it names the hours it would take, and says why a real start would be refused.
3. The launcher: `deploy/cron/exopipe3-drive-keep.sh` in the crontab of the driver's user on one node, every 5 min; or, by an
   administrator, `deploy/systemd/exopipe3-drive.service`. Fill in `deploy/systemd/exopipe3-drive.env.example` for either.
4. `front.RAW_FIRST_NIGHT` = the coming night.
5. Alarms: `<driver root>/alarms.log`; set `driver.ALARM_CMD` to have each line sent.

## Switching off

`touch <driver root>/STOP`, then SIGTERM to the process that `<driver root>/LOCK` names. Its Slurm jobs go on to their end
(`scancel` stops them). To keep the driver and take no new hours: `front.RAW_FIRST_NIGHT = None`, and restart it.

## What it deletes

Phase 2's folder on the node's own disk, after the copy on Lustre has been checked file by file; the engine's working files; and once a
day the superseded versions of the review pages (`serve --stages retire --retire-apply`, `driver.PERIODIC`). No raw data, no archived file.
