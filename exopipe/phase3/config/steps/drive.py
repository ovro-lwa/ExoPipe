"""Configuration of `exopipe3 drive` - the per-hour driver: Slurm jobs for each night-hour's chain, and the periodic jobs.

Design: exopipe_ops/refactor_20261012/plan/ORCHESTRATION_DESIGN_20261117.md sections 5.2-5.3 and plan step 3 (Gregg approved
2026-11-17 "Proceed asap!"; 2026-11-24: no Slurm reservations, campaigns are ordinary queued jobs). Per run: --set driver.KEY=VALUE
or --config FILE; `exopipe3 config --section driver` lists the keys. Host names live in the site file (NODE_POOLS), never here.
"""
from exopipe.phase3.config import _Section


class driver(_Section):
    """`exopipe3 drive`: one small process (`drive loop`) that each minute finds the hours to run, submits each hour's chain
    (runner.CHAINS[CHAIN]) as Slurm jobs linked by afterok, reads progress from the runner's chain record of the hour (the
    stage records), resubmits a stage that ended without done, no-input or refused, books disk space before a chain is
    submitted, and submits the periodic jobs."""
    NULLABLE_KEYS = ('ROOT', 'FIRST_NIGHT', 'NODE_POOL', 'STEP_RESOURCES_MEASURED', 'PARTITIONS', 'CUBES_LIST', 'NEW_COADDS_READY')
    # Driver state: hours/<epoch>.json (one per hour in flight or waiting; it holds the hour's Slurm submissions and its
    # space booking), finished/<epoch>.json, periodic.json, requests/ (drive add / retry), LOCK (one driver at a time).
    # None = <runner.JOBS_ROOT>/_driver, beside the runner's job records (the runner lists only jobs, never '_' entries).
    ROOT = None
    CHAIN = 'epoch'              # runner.CHAINS name of the per-hour chain (DESIGN 12.1); its closing steps: runner.CHAIN_FINALLY
    # Automatic discovery of new hours: an hour <LST>_<date> with date >= FIRST_NIGHT whose latest Phase 2 run directory
    # (core/inputs.latest_science_dir) holds PHASE2_READY_FILE. None = no discovery: hours enter only by `drive add`. Set at
    # the cutover (the first continuous night): every earlier hour is backlog, added by list.
    FIRST_NIGHT = None
    # Phase 2's last write of an hour run in per-hour mode (--defer_email: the hour's one email is sent at the end of Phase 3,
    # steps/notify.py). Mirror of exopipe/phase2/phase2_science_agg.py DEFERRED_EMAIL_FILE under the run's QA/.
    PHASE2_READY_FILE = 'QA/email_deferred.json'
    # Slurm partition per tier (design 5.2): 'night' = the real-time tier (hours found by discovery), 'backlog' = tier 0 (hours
    # added by list, and the periodic jobs). In the Slurm configuration of 2026-12-29: {'night': 'general', 'backlog': 'lowprio'}, where
    # a job of 'general' (PriorityTier 1) preempts one of 'lowprio' (0; it is requeued). The prepared configuration
    # (plan/slurm_conf_20261124/slurm.conf.proposed; an administrator applies it) has partitions of ExoPipe's own:
    # {'night': 'exopipe_night', 'backlog': 'exopipe_backlog'}. They are named in the settings of the driver, not here: without them
    # `drive loop` submits nothing, the periodic jobs neither. A partition
    # sinfo does not list for the driver's user (not applied, or a group it may not use) is refused: `drive loop` / `drive
    # tick` exit 2 naming it, and an hour of that tier waits with the reason (core/driver.partition_refusal). None = not
    # configured: the driver submits nothing of that tier.
    PARTITIONS = None
    # Nodes an hour's chain may run on: a site NODE_POOLS name or host[,host] (runner.parse_nodes). One node per hour, chosen
    # at submission as the node with the most booked-for room on its scratch disk; every stage of the hour runs there (the
    # runner's chain rule: one node runs every step of an item, which share node-local scratch). None = give --nodes.
    NODE_POOL = None
    # Catch-up windows (design 5.3): hours in flight at once per tier (submitted and not finished), in the order of
    # core/driver._order_key. Hours beyond the window wait in hours/ (MaxJobCount is 10,000 jobs; a chain is about 23 jobs).
    WINDOW_HOURS = {'night': 24, 'backlog': 4}
    # Resubmissions of one stage of an hour that ended without done, no-input or refused (error, killed, timeout, node
    # failure, out of memory), counted per stage; after them the hour ends 'failed' and its closing steps run. The closing
    # job counts its own lost jobs, all together: after RETRY of them (at least one) the peel measurements are given up and
    # the next closing job sends the email at once; the email then has RETRY resubmissions (driver.closing_job_limits).
    RETRY = 2
    # Space booking (design 5.3, requirement 9): before an hour's chain is submitted, SCRATCH_BOOK_BYTES are booked on the
    # chosen node's scratch disk (site SCRATCH_ROOT[host]), and refused unless the disk's real free space minus every other
    # booking minus SCRATCH_FLOOR_BYTES holds them. The bookings are the hours' records (released when an hour finishes).
    # An hour that has submitted jobs keeps its node on every later booking (its scratch is there).
    # Measured on lwacalim07 on 2026-12-29 (every 2 min for half an hour): the folders of one hour in the chain held up to 11 GB, and the
    # free space of the disk varied by 46 GB, with four hours in the chain and the work of others.
    # The 10-second and 1-minute searches, which the chain does not run now, need 520e9 (design section 2, table).
    SCRATCH_BOOK_BYTES = 15e9    # B per hour: the 11 GB and a third
    # B kept free on that disk: below 200 GB the 10-minute search refuses to start (search_sublst.FAST_MIN_FREE_GB); and the 46 GB
    SCRATCH_FLOOR_BYTES = 250e9
    # Destination bookings on shared storage: {path: (B per hour, B floor)}, checked with statvfs on the driver's host.
    # Empty until the per-hour product volume is measured (design plan step 2: one hour of Phase 2-3 as Slurm jobs).
    SHARED_BOOK = {}
    # The 10-second cubes of new hours, made by the Snapshot fleet (core/cubes.py). CUBES_LIST: the file from which the fleet takes them
    # first, one line "<LST> <date>" each (/lustre/gh/main/exopipe_ops/snapshot_batch/new_hours_v2.txt); None = the driver asks for none and
    # no hour waits. The fleet needed 5.5 h for LST 05h of 2026-11-07 (one GPU, from its claim to the manifest), and its three nodes do
    # 13 to 15 hours of data per day (2026-12-28 and 29). So a night of 11 hours takes it most of a day. The wait allows for the 10 to 20
    # hours of every LST that go on together when its new co-adds are there (NEW_COADDS_READY): 11 LSTs are 110 to 220 hours, beside the
    # new nights. An hour that waits holds no booking, no place and no license.
    CUBES_LIST = None
    CUBES_ALARM_H = 24.0         # h after the hour was asked for: one ALARM line
    CUBES_WAIT_H = 720.0         # h after it: the chain goes on, and its 10-minute steps refuse an hour without cubes
    # The hours made by v2's Phase 1 stop after Phase 2 until their LST has new co-adds, made from 10 to 20 of them (Gregg 2026-12-30;
    # core/new_coadds.py). The folder with one file <LST>.json per LST whose new co-adds are installed; while a file is missing, the
    # hours of its LST wait. None: no hour waits (a trial that is to run the chain).
    NEW_COADDS_READY = '/lustre/gh/main/phase3/new_coadds_ready'
    # Slurm resources of a stage job by the chain step's name (its first word: search, frames, ...); 'default' for the rest.
    # Every job gives --time and --mem (DefaultTime unset, DefMemPerNode UNLIMITED). Not measured: plan step 2 reads each
    # stage's peak memory and time from sacct, which the driver records per submission. The time holds the longest step of 28 hours
    # run on lwacalim07 from 2026-12-25 to 28, four at a time: a deep search, 8.5 h (6 of the 28 took longer than 6 h).
    STEP_RESOURCES = {'default': {'cpus': 16, 'mem': '100G', 'time': '12:00:00'}}
    # Where STEP_RESOURCES come from. None = NOT MEASURED: the values above are placeholders (one set for every step), not a
    # measurement. The run of one hour end to end under Slurm (design plan step 2, cutover row 38) replaces STEP_RESOURCES with
    # each step's measured peak memory and time and sets this to that run's record (its ledger ID). The driver prints it in
    # `drive status` and at the start of `drive loop`, and records it with each stage submission.
    STEP_RESOURCES_MEASURED = None
    # The closing job: the peel measurements, then the hour's email. The measurements are the larger part. Measured 2026-12-22 on
    # lwacalim07 (2 cores, load average about 100) for the hour with the most peel data on disk, LST 11h 2026-12-22 (15 solution
    # files, 14.5 GB read from Lustre): 482 s wall, 508 s of CPU, 2.5 GB peak memory. A job killed for memory in the
    # measurements is not repeated for ever, and one stopped at this time limit is not repeated: the next closing job sends the
    # email, which says so (driver.run_finally).
    FINALLY_RESOURCES = {'cpus': 2, 'mem': '8G', 'time': '01:00:00'}
    # The licenses that every stage job of a Phase 3 chain requests, as sbatch --licenses; '' = none. front.LICENSES: those of the front
    # end's jobs. At most 6 jobs that read or write Lustre heavily may run at once (design 5.1).
    LICENSES = 'lustre_heavy:1'
    # Slurm knows no licenses today and refuses a job that requests one. Therefore the driver counts those named here itself
    # (core/driver.license_wait) and does not pass them to sbatch. 0 once slurm.conf has Licenses=lustre_heavy:6 (the prepared one).
    LICENSE_LIMITS = {'lustre_heavy': 6}
    # Slurm job names: <prefix><epoch>.s<k> (stage k, 0-based), <prefix><epoch>.fin (closing job), <prefix>periodic.<name>.
    # The driver finds an hour's live jobs by these names (squeue), and links a stage to its parent with afterok plus
    # singleton (two jobs of one stage never run at once).
    JOB_PREFIX = 'exo3_'
    # How a chain step runs: <runner job's python> STEP_HEAD <step argv> (the runner's chain: python -m exopipe.phase3 <step>).
    STEP_HEAD = ('-m', 'exopipe.phase3')
    # Every ALARM line of the driver's log is also appended to <driver root>/alarms.log and given to ALARM_CMD (a command line, e.g. a
    # program that sends mail) as its one argument, '' = none; the same line once in ALARM_REPEAT_S.
    ALARM_CMD = ''
    ALARM_REPEAT_S = 3600        # s
    POLL_S = 60                  # s between two passes of `drive loop` (design 5.3: each minute)
    # Discovery back-off: an hour whose Phase 2 run is not ready is looked at again after a delay that starts at POLL_S and
    # doubles up to this cap (so a date that never becomes ready costs one Lustre look per cap, not one per pass); the cap is
    # also the longest wait between Phase 2's ready file and the hour's discovery.
    DISCOVER_BACKOFF_MAX_S = 900     # s
    # Periodic jobs: name -> argv after the interpreter ({deep_run} and the other runner.CHAIN_VARS are filled in, and the
    # driver's --config / --set for the steps appended: core/driver.periodic_argv), period (hours; 0 = not scheduled), tier,
    # resources, and optionally 'site_host': the site file key naming the host the job runs on (default: the first node of
    # the driver's pool). Each is submitted when its period has passed since its last submission and no job of it is live;
    # one that ends other than COMPLETED with exit 0 prints an ALARM line in the driver's log. The TESS orbit table refresh
    # runs daily (plan/CUTOVER_READINESS.md TESS item: complete when the table reaches now + 14 days). The readers keep
    # refreshing it themselves (pages_deep.TESS_REFRESH_IN_READER True) until the cutover starts `drive loop`; that switch is
    # the cutover's.
    # The served-version retention (cutover row 8: without it the versions of the served runs grow /fast by about 36-40 GB a
    # day): `serve --stages retire --retire-apply` - the dry run (its plan written) and that plan applied, keeping what
    # lib/serve/versions.py RETENTION keeps (the pointer's version, the newest serve.RUN_VERSIONS_KEEP sealed versions, held
    # versions, live builds, an owed catch-up's old version) and, unattended, every adopted legacy run - on the host that
    # holds the served runs (site REVIEW_HOST, where pages.PLACE_TARGET places them). DAILY (every_h 24): Gregg approved an
    # unattended retire on 2026-12-08 ("Sure"), and the review server's page backends hold the versions their pages read
    # while a page built on them is served or saved (lib/serve/two_port.py take_holds; versions.py HOLDS), so a daily retire
    # never deletes a version a built page, a page being swapped in or a saved page state still reads. The hub must run that
    # code before the first scheduled retire (a front restart on a new tree also holds for the backends it adopts,
    # Backends._holds_round). The per-LST runs Run_SLST<hh>B are versioned too and have no entry: the pages step retires their
    # older versions when it places a new one (lib/pages/tier_sublst.retire_older).
    PERIODIC = {'tess-orbits': {'argv': ('-m', 'exopipe.phase3.lib.pages.tess_orbits'), 'every_h': 24, 'tier': 'backlog',
                                'cpus': 1, 'mem': '2G', 'time': '00:15:00'},
                'serve-retire-sublst': {'argv': ('-m', 'exopipe.phase3', 'serve', '--tier', 'sublst', '--stages', 'retire',
                                                 '--retire-apply', '--cores', 'none'),
                                        'every_h': 24, 'tier': 'backlog', 'site_host': 'REVIEW_HOST',
                                        'cpus': 1, 'mem': '4G', 'time': '02:00:00'},
                'serve-retire-deep': {'argv': ('-m', 'exopipe.phase3', 'serve', '--tier', 'deep', '--run', '{deep_run}',
                                               '--stages', 'retire', '--retire-apply', '--cores', 'none'),
                                      'every_h': 24, 'tier': 'backlog', 'site_host': 'REVIEW_HOST',
                                      'cpus': 1, 'mem': '4G', 'time': '02:00:00'}}
    # The hour's production record in the retention table (cutover row 40; retention.RAW_ROOT and lib/retention/table.py):
    # once an hour's chain has ended and its closing job has run, the driver can run `exopipe3 retention record` for it (the
    # UTC range of the LST hour Phase 1 processes for that date, core/sidereal.py; the subbands BY EVIDENCE: those whose
    # units ended done in every step of RETENTION_EVIDENCE_STEPS, minus refused cells - core/driver.retention_subbands, which
    # fails closed) and the hour moves to finished/ only after it is written or found not owed.
    # OFF (False) until Gregg rules which stage's success releases an hour's raw data (Phase 1/2 or Phase 3); a later change sets
    # the evidence and turns this on with his rule. 13 MHz, which no chain step works on, joins the hour's record on the front
    # end's evidence (core/driver.imaged_only_done). The per-hour Phase 1/2 stages are the front end's (core/front.py: one record
    # per Phase 1 subband under <driver root>/front/<epoch>/), outside the chain, so evidence from them for the others needs that
    # change too (RETENTION_EVIDENCE_STEPS names chain steps). Off, no hour gets a production
    # record, so no raw data expire. (With the Phase 3 chain as shipped no hour would be recorded anyway: the SI-G9
    # association unit refuses every hour with a cell that names no subband.) The hour records 'off'.
    RETENTION_RECORD = False
    # The chain steps (runner.step_label of a step, e.g. 'search --tier sublst') whose done units per subband are the
    # evidence that the hour's raw data of that subband went through the pipeline. Empty = no evidence: no record (the hour records 'none').
    RETENTION_EVIDENCE_STEPS = ()
    # A failed `retention record` (a refusal, e.g. the production-root guard before the cutover; an exception) prints an
    # ALARM line and is tried again after RETENTION_RETRY_S, doubling per attempt up to RETENTION_RETRY_MAX_S; `drive
    # retention-skip --epochs E --reason TEXT` releases the hour without a record. Each record runs at most
    # RETENTION_TIMEOUT_S; a pass runs at most RETENTION_PASS_MAX records and starts none after RETENTION_PASS_BUDGET_S
    # seconds of them (the rest wait for the next pass), so the records never hold the pass up for long.
    RETENTION_RETRY_S = 900      # s
    RETENTION_RETRY_MAX_S = 21600    # s
    RETENTION_TIMEOUT_S = 120    # s
    RETENTION_PASS_MAX = 4
    RETENTION_PASS_BUDGET_S = 180    # s
    # Slurm commands (a command line each; the data-free tests point them at tests/fake_slurm.py)
    SBATCH = 'sbatch'
    SQUEUE = 'squeue'
    SACCT = 'sacct'
    SCANCEL = 'scancel'
    SINFO = 'sinfo'              # node states: a pending job's node that is down or drained is rebooked (core/driver.advance)
    # Each job's command runs as a job step under SRUN (with --ntasks=1 --cpus-per-task=<the job's cpus> --export=ALL): a
    # cancelled, preempted or timed-out job then sends SIGTERM to the step's task (the stage process, which passes it on to
    # the chain step once; core/driver._Term), before SIGKILL after KillWait. Without a job step the batch script's processes
    # got no SIGTERM (2026-11-24, Slurm 24.05.2: job 264102 SIGKILLed after 30 s; with srun, jobs 264227 and 264229 got
    # SIGTERM at scancel and at the time limit). '' = no step (the command runs in the batch script).
    SRUN = 'srun'


class front(_Section):
    """The per-hour front end of `exopipe3 drive` (core/front.py): before an hour's Phase 3 chain, v2 Phase 1 for each subband
    (one Slurm job per subband; PHASE1_ROUTE 'cpu': exopipe/phase1/process_subband.py --mode hour, all at once), then the wideband
    step (exopipe/phase1/post_process_science.py --defer_email), then Phase 2 with --defer_email on node-local /fast
    (exopipe/phase2/phase2_controller.py), then the copy-out of its run to the Phase 2 root on Lustre; each a stage with its
    record, resubmitted on failure (driver.RETRY), refusals recorded. Roots: core/front.roots (the one root rule:
    paths.PHASE1_ROOT / PHASE2_ROOT after the cutover, PHASE1_TEST_ROOT / PHASE2_TEST_ROOT in the window); raw:
    core/new_hours.raw_root.
    plan/ORCHESTRATION_DESIGN_20261117.md section 5 keeps production CPU Phase 1 on ORCA/Celery: this is the v2 path for test
    hours and reruns, off by default; a production night's hour enters at the wideband step from ORCA's Phase 1 output
    (`drive add --phase1-root`)."""
    NULLABLE_KEYS = ('SUBBANDS', 'PYTHON', 'RAW_FIRST_NIGHT')
    # Which hours run it: an hour added (`drive add`, `drive tick --epochs`) while ENABLED is True, decided at its first start
    # and kept in its record; never an hour found by discovery (its Phase 2 has ended). False = the driver as before (Phase 3
    # only). An hour added with `drive add --phase1-root <root>` enters at the wideband step whatever ENABLED says (an
    # explicit request per hour). Whether a first night may run CPU Phase 1 is Gregg's call
    # (plan/CUTOVER_REMAINING_REBASELINE_20261208.md Track 1 step 4).
    ENABLED = False
    # Phase 1 of an hour, decided at its first start and kept in its record: 'cpu' (process_subband.py) or 'gpu' (the plan of the
    # hour, then per subband the GPU engine and its gate). Design: STEP5B_GPU_PHASE1_DESIGN_20261130.md, approved 2026-12-27.
    PHASE1_ROUTE = 'cpu'
    # The automatic start of new hours (core/new_hours.py): every hour <LST>_<date> with date >= RAW_FIRST_NIGHT ('YYYY-MM-DD', UT) that the
    # array records. None = off: hours enter by `drive add` only. `drive loop` refuses to start with it while ENABLED is False,
    # PHASE1_ROUTE is not 'gpu', or the GPU route would refuse every hour.
    RAW_FIRST_NIGHT = None
    # An hour of which a smaller share than this lies within Phase 1's Sun limits is not taken (0.6: as many sets may be missing for the
    # Sun as may be missing for other reasons, engine_settings.MAX_MISSING_FRACTION).
    RAW_DARK_SHARE = 0.6
    RAW_GRACE_S = 1800           # s after an hour's end: from then on it is taken without the sets that have not arrived
    # Mean run time of one GPU job, for the question whether an hour can still be read before its raw data are deleted: 31 GPU-minutes
    # per subband and hour (STEP5B_GPU_PHASE1_DESIGN_20261130.md, run times: LST 07h 2026-12-09 at 50 MHz; the hardest one took 48);
    # on 2026-12-29 two jobs side by side took 2,183 s at 82 MHz, 2,170 s at 78 MHz and about 1,870 s at 55 MHz each.
    ENGINE_JOB_S = 2100
    # Phase 1 subbands of an hour; None = instrument.ALL_SUBBANDS (the 15 of 18-82 MHz), and on the GPU route 13 MHz too (images
    # and photometry only: exopipe/common/imaged_subbands.py; an hour without it is complete). A subset of the 15
    # is refused at the hour's start unless the cell is listed in ALLOW_INCOMPLETE_CELLS_FILE (then Phase 2 runs with
    # --allow_incomplete), as production's Phase 2 batch (exopipe_ops/run_phase2_batch_rbf.sh: a cell gets --allow_incomplete
    # only when listed in batch_progress_rbf/allow_incomplete_cells.txt, "<lst> <date>" per line; Gregg 2026-07-10).
    SUBBANDS = None
    ALLOW_INCOMPLETE_CELLS_FILE = '/lustre/gh/main/exopipe_ops/batch_progress_rbf/allow_incomplete_cells.txt'
    # Interpreter of Phase 1, the wideband step and Phase 2; None = the driver's own (sys.executable).
    # Phase 1 runs in pipeline_config.REQUIRED_CONDA_ENV (py38_orca_nkosogor), which has casacore.
    PYTHON = None
    # The folder of the calibration's records, calibration_table_<night>.json, one per night, new or archived. GPU route: the record
    # names the bandpass table (an hour waits until its night has one) and the antennas that stay out of Stokes V. CPU route: an
    # hour of a night whose record names such antennas, or without a record, is refused. '' until the calibration of v2 runs: every
    # hour is refused.
    CAL_RECORDS = ''
    # The calibrations made by the driver itself (core/calibrations.py: when, which nights, and when the records count); off while
    # either key is ''. CAL_CODE: a checkout of the calibration's repository at the commit that phase1/calibration_step.py pins.
    # CAL_ROOT: a folder with the program's store of earlier runs (template_store), its file xy_antenna_pattern.npz, and results.
    # CAL_BEAMFORMER: the folder from which the beamformer takes its tables, '' = v2 publishes none. Set it only when the daily
    # calibration, which publishes them today, has been stopped (the cutover, Gregg's).
    CAL_CODE = ''
    CAL_ROOT = ''
    CAL_BEAMFORMER = ''
    # The bandpass table of the CPU route has no key here: the operator names it for the hour (`drive add --bp-table PATH`), as
    # ExoPipe V1's pipeline_controller.py --bp_table; not named, or not existing, the hour is refused at its first start
    # (core/front.py; `drive add` itself refuses a table that does not exist).
    # The XY-phase table of every night (process_subband --xy_table), as production's
    XY_TABLE = '/lustre/gh/polcal/xyphase_delay_pos_3.8643ns.Xf'
    # Phase 1 flags: the last production ORCA run's flags (/opt/devel/nkosogor/nkosogor/distributed-pipeline
    # deploy/logs/calim03.log: --peel_sky --peel_rfi --hot_baselines --clean_snapshots --skip_science --compress_snapshots
    # --cleanup_nvme) that v2's process_subband accepts. v2 has no --clean_snapshots or --compress_snapshots and cleans its
    # /fast work directory by default (--skip-cleanup keeps it), so those three are not passed (an unknown flag would end every
    # subband with exit 2). --skip_science: Phase 1 ends after imaging, its quality gates, the movies and the archive. The beam
    # correction is Phase 2's (Gregg 2026-12-13), so v2's --skip_science also leaves out Phase 1's beam-corrected copies.
    PHASE1_FLAGS = ('--peel_sky', '--peel_rfi', '--hot_baselines', '--skip_science')
    # Production's Phase 1 models and settings, as one value: ORCA's orca/resources/subband_config.py:87-150 (the deploy of
    # calim03.log; CALIB_DATA left out: SkyCoord objects, the same in v2's pipeline_config). Passed to every Phase 1 process
    # (phase_roots EXOPIPE_PHASE1_SETTINGS, set as pipeline_config.<name>; v2's pipeline_config itself stays production's
    # text, dewarp gate G-D0b). Against v2's own values this adds PEELING_PARAMS' rfi_ld_library_path (the ttcal_dev peel's
    # library path; v2's peel now honors it as production's subband_tasks.py:590-593), beam/minuvw/maxiter/tolerance (the
    # same as 'args') and PEEL_SOLUTION_STAGES (unused: v2 has no --save_peel_solutions). Production's AOFlagger strategy
    # (subband_config.py's AOFLAGGER_STRATEGY) is left out: v2's AOFlagger step runs only its own ruled strategy file
    # (phase1/aoflagger_step.py, peel-port item 8), and no module may read that key (tests/test_aoflagger_item8.py). v2 uses
    # only the amplitude, heat-map and bad-antenna keys of HOT_BASELINE_PARAMS (phase1/hot_baseline_step.py); the values are
    # passed all the same.
    PHASE1_SETTINGS = {
        'PEELING_PARAMS': {'sky_env': 'julia060', 'rfi_env': 'ttcal_dev', 'rfi_ld_library_path': '/opt/lib',
                           'sky_model': '/lustre/gh/calibration/pipeline/reference/sources/sources.json',
                           'rfi_model': '/lustre/gh/calibration/pipeline/reference/sources/rfi_43.2_ver20251101.json',
                           'beam': 'constant', 'minuvw': 5, 'maxiter': 5, 'tolerance': '1e-4',
                           'args': '--beam constant --minuvw 5 --maxiter 5 --tolerance 1e-4'},
        'PEEL_SOLUTION_STAGES': ('sky',),
        'VLSSR_CATALOG': '/lustre/gh/calibration/pipeline/reference/surveys/FullVLSSCatalog.text',
        'BEAM_MODEL_H5': '/lustre/gh/calibration/pipeline/reference/beams/OVRO-LWA_MROsoil_updatedheight.h5',
        'HOT_BASELINE_PARAMS': {'run_uv_analysis': True, 'run_heatmap_analysis': True, 'uv_sigma': 7.0, 'heatmap_sigma': 5.0,
                                'bad_antenna_threshold': 0.25, 'uv_cut_lambda': 4.0, 'uv_window_size': 100,
                                'apply_flags': True}}
    # Phase 2's working directory on node-local /fast (Phase 2 writes nothing on Lustre, as production's): PHASE2_WORK_ROOT after the
    # cutover, PHASE2_WORK_TEST_ROOT in the window (core/front.roots). The first lies in the folder of user pipeline, which runs v2
    # (Gregg 2026-12-30) and cannot write in PHASE2_WORK_BEFORE, the folder of production's Phase 2 until then
    # (phase2_config.PHASE2_WORKING_DIR), which no test may touch. The copy-out stage then copies the run to the Phase 2 root,
    # checks every file's size and sha1 against the /fast source, and only then removes the /fast copy.
    PHASE2_WORK_ROOT = '/fast/pipeline/exopipe_phase2'
    PHASE2_WORK_BEFORE = '/fast/gh/main/phase2'
    PHASE2_WORK_TEST_ROOT = '/fast/gh/main/exopipe_v2_test/phase2'
    # Phase 1's copies of the Jupiter-flagged integrations (jupiter_flag_qa.JOVIAN_ROOT, production's
    # /lustre/gh/main/phase3/jupiter/phase1_flagged, a PRODUCTION_ROOTS path): in the window they go under the Phase 1 test
    # root, <PHASE1_TEST_ROOT>/<JUPITER_TEST_SUBDIR>; after the cutover to production's (the Jovian chain reads it there), JUPITER_ROOT.
    JUPITER_ROOT = '/lustre/gh/main/phase3/jupiter/phase1_flagged'
    JUPITER_TEST_SUBDIR = '_jupiter/phase1_flagged'
    # The wideband step's flags besides --run_dir and --defer_email (always given). --skip_science: the stacks and the report only
    # (Phase 1's images are not beam-corrected: Phase 2 makes the flux check on corrected ones, Phase 3 photometry and searches)
    WIDEBAND_FLAGS = ('--skip_science',)
    # Phase 2's flags besides --lst, --date, --run_label and --defer_email (always given; --allow_incomplete for a listed
    # cell): production's (run_phase2_batch_rbf.sh: --cascade_method rbf --skip_photometry --skip_transients). And
    # --phase1_wait_max 0: Phase 2 starts only after every subband stage ended done or refused, so its own wait for Phase 1
    # (7200 s by default) could only hold the job.
    PHASE2_FLAGS = ('--cascade_method', 'rbf', '--skip_photometry', '--skip_transients', '--phase1_wait_max', '0')
    # Phase 2's environment, production's (run_phase2_batch_rbf.sh). Without the thread limit every process of the run starts one
    # linear-algebra thread per core: on LST 03h 2026-12-26 one pass of the anchor fit then took 58-109 s instead of 1.2-1.8 s (two
    # runs side by side on 48 cores of lwacalim09, 2026-12-27; the same anchors were rejected).
    PHASE2_ENV = {'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'FULLBAND_WORKERS': '2',
                  'CUDA_VISIBLE_DEVICES': ''}
    # The programs: a path under the package root, then fixed arguments (the data-free tests point them at a fake)
    PHASE1_PROGRAM = ('exopipe/phase1/process_subband.py', '--mode', 'hour')
    PLAN_PROGRAM = ('exopipe/phase1/night_plan.py',)
    CAL_PROGRAM = ('exopipe/phase1/calibration_step.py',)
    # The nodes of the calibration runs: this pool of the site file, as GPU_POOL below, but only nodes without a data recorder (the
    # step refuses the others).
    CAL_POOL = 'calibration'
    ENGINE_PROGRAM = ('exopipe/phase1/engine_step.py', '--gate')
    WIDEBAND_PROGRAM = ('exopipe/phase1/post_process_science.py',)
    PHASE2_PROGRAM = ('exopipe/phase2/phase2_controller.py',)
    # The GPU route. PLAN_FLAGS: night_plan.py's besides the hour's own. ENGINE_FLAGS:
    # the engine's checkouts, ('--gsi', <path>, '--ttcalx', <path>), at the commits that engine_settings.py pins; empty until Gregg
    # has signed off the versions, and the hour is refused until then. ENGINE_WORK_ROOT: on the node's own disk, in the folder of user
    # pipeline.
    PLAN_FLAGS = ()
    # The nightly recording of the signals that antennas pass to each other (phase1/cross_talk.py; Gregg 2027-01-01: "if it is not shown to
    # be detrimental to the data, the subtraction should happen", every subband). CROSS_TALK_ROOT: the folder with one folder per night;
    # '' = the plans name no files. An hour waits for the record of its night until CROSS_TALK_UNTIL_H (hours after 00:00 UTC; the record
    # is expected at about 3:15). A subband whose file of the night did not pass takes what CROSS_TALK_WITHOUT_OWN says: 'last-passing',
    # the newest earlier file made with the same analog settings, or 'none'.
    CROSS_TALK_ROOT = ''
    CROSS_TALK_UNTIL_H = 6.0
    CROSS_TALK_WITHOUT_OWN = 'last-passing'
    ENGINE_FLAGS = ()
    ENGINE_WORK_ROOT = '/fast/pipeline/exopipe_engine'
    # An hour starts on the GPU route only when the file system of the Phase 1 root has room for it above the floors of the section
    # space (the run user's quota and the free space): this many bytes per subband, and as many for each subband of the other GPU
    # hours that has not ended. Images: 2.4-4.7 GB per subband (LST 07h 2026-12-26, 10 subbands); peeling solutions: about 0.8 GB.
    # The kept hour (about 37 GB per subband) is not written yet: raise this with it.
    ENGINE_SUBBAND_BYTES = 8e9
    # The nodes of the GPU jobs: this pool of the site file, NODE_POOLS[GPU_POOL] = [(host, jobs at a time), ...]. Slurm knows no
    # GPUs yet, so the driver names the node, the one with the fewest GPU jobs. A job that finds no free GPU within GPU_WAIT_S (s),
    # or no turn to load raw data within engine_settings.LOADING_WAIT_S, or a recording node on which heavy work must wait
    # (RECORDER_IDLE_CMD: exit 1, or no answer within RECORDER_ASK_S, s), ends as 'waiting': not a failure, and the driver leaves
    # that node alone for GPU_PAUSE_S (s). A node without a recorder is not asked (runner.FREE_CORES_CMD).
    GPU_POOL = 'phase1_gpu'
    GPU_WAIT_S = 600
    GPU_PAUSE_S = 900
    # After every so many waits of one stage in a row an ALARM line: a cause that does not pass by itself (a memory bank that stays full)
    # would else hold the hour until its raw data are gone.
    WAITS_ALARM = 3
    RECORDER_IDLE_CMD = 'bash /lustre/gh/main/exopipe_ops/recorder_idle.sh'
    RECORDER_ASK_S = 60
    # The nodes of the stages without a GPU (plan, wideband, Phase 2, Phase 1 on CPUs): this pool of the site file; Slurm chooses among
    # them. '' = every node of the partition, also those lent to others.
    CPU_POOL = ''
    # The files that a stage writes on its node's own disk while it runs (B). It starts only when the disk holds them above
    # WORK_FLOOR_BYTES, else it ends as 'waiting' and the node is left alone as above. The floor also covers the second GPU job of a
    # node, if both start at once. engine: the engine's spill file, 38 GB, with a fifth to spare, and a copy of the raw sets, 37 GB
    # with a tenth to spare (archived sets only). phase2: finished runs hold 27, 29 and 36 GB before the copy-out (three runs of
    # December 2026), and the working files of a run beside them.
    WORK_BYTES = {'engine': 90e9, 'phase2': 60e9}
    WORK_FLOOR_BYTES = 100e9
    # The fewest recorder-free cores with which a stage starts; with fewer it ends as 'waiting'. Slurm does not know the cores of the
    # recorders yet: a job may be given some of them, and its programs are kept off those (driver.stage_cores).
    MIN_CORES = {'engine': 8, 'phase2': 16}
    # Slurm resources per stage kind. Not measured. phase1: the Pipe_ and Image jobs of an exclusive node
    # (pipeline_config.get_image_resources: 32 CPUs, 128 GB); with --peel_sky or --peel_rfi the Peel array ran 4 sets at once
    # at 8 CPUs and 90 GB each, so 360G then. wideband: the Science_Agg job (16 CPUs, 64 GB). phase2: production's batch
    # capped a run at 5 h (run_phase2_batch_rbf.sh JOB_TIMEOUT 18000 s); 8 h kept here, and a resubmission after a Slurm
    # TIMEOUT says so in the hour's record and the driver's log. copyout: the Phase 2 run's copy to Lustre, its check, and
    # the removal of the /fast copy (on Phase 2's node). plan and engine (the GPU route's subband job): the engine is stopped after
    # engine_settings.TIMEOUT_S (1.8 h), before it up to 1.3 h of waits; two of its jobs fit on a node with two GPUs, 26 recorder-free cores and 400 GB for one user.
    # calibration: one run, stopped after calibration_step.TIMEOUT_S (1 h); before it a wait for the turn to load raw data.
    RESOURCES = {'phase1': {'cpus': 32, 'mem': '128G', 'time': '08:00:00'},
                 'plan': {'cpus': 4, 'mem': '16G', 'time': '01:00:00'},
                 'engine': {'cpus': 12, 'mem': '100G', 'time': '04:00:00'},
                 'calibration': {'cpus': 12, 'mem': '100G', 'time': '03:00:00'},
                 'wideband': {'cpus': 16, 'mem': '64G', 'time': '04:00:00'},
                 'phase2': {'cpus': 32, 'mem': '200G', 'time': '08:00:00'},
                 'copyout': {'cpus': 4, 'mem': '16G', 'time': '04:00:00'}}
    # Licenses per stage kind (driver.LICENSES, driver.LICENSE_LIMITS); a kind not listed requests driver.LICENSES.
    # 'engine' requests none: it reads about 120 GB (358 sets) over its whole run, and holding a license that long would keep
    # Phase 2 and the copy-out waiting. The places of GPU_POOL are the limit: they are all the engine jobs there can be at once.
    # 'plan' reads headers, 'wideband' a few GB of images.
    LICENSES = {'phase1': 'lustre_heavy:1', 'plan': '', 'engine': '', 'wideband': '', 'phase2': 'lustre_heavy:1',
                'copyout': 'lustre_heavy:1'}
