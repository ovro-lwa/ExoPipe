"""Configuration of `exopipe3 notify` - the hour's one email (the Phase 2 report plus the Phase 3 highlights).

Per run: --set notify.KEY=VALUE or --config FILE; `exopipe3 config --step notify` lists the section.
"""
from exopipe.phase3.config import _Section


class notify(_Section):
    """`exopipe3 notify`. Gregg 2026-11-12: "one email at the end of Phase 3 that is close to identical to the current one
    in what is included, just with the transient and forced photometry highlights added"; transients: "Ideally I want real
    transients not junk" (the candidates that pass the filters below and every default filter of their served page, most
    significant first);
    targets of the Hot / Warm Jupiter and 10 pc samples: "Just detections!!". The recipients, the mail account and the Slack
    webhook are Phase 2's (exopipe/common/phase2_config.py): this section adds none."""
    # SENT: Gregg's go 2026-12-17 after the test send of 10h 2026-12-12 ("The email looks fine"); ruling 2026-12-13:
    # "I want an email for every hour. 211 emails is not a problem". The recipients are Phase 2's list.
    # --set notify.SEND=False writes the email (<out>/notify/<item>.eml, .html) instead of sending it.
    SEND = True
    # The Phase 2 report of an hour that waits for the new co-adds of its LST (`notify --before-phase3`, core/new_coadds.py; the ruling of
    # 2026-12-30 lets such an hour wait for weeks, and its one email comes at the end of Phase 3). False: it is written to
    # <out>/notify/<item>_before_phase3.eml and .html and nothing is sent, until Gregg has said that he wants this second email.
    SEND_BEFORE_PHASE3 = False
    # HELD until every step is allowed: Gregg 2026-12-17, after reading the chain section of an hour's email (17 of 25
    # steps not yet allowed to write production): "there's no point sending the emails until all of these steps are
    # ready". While a writer step of the per-hour chain may not write production in the code the email runs in
    # (cli.epoch_steps_not_allowed), or the hour's chain record names a step not allowed, the email is written to
    # <out>/notify/<item>.eml and .html and NOT sent; the hour's retry once the keys have entered sends it.
    HOLD_UNTIL_ALL_STEPS_ALLOWED = True
    # Amended by Gregg the same day: "Should the emails start once the 10-minute and 1-hour steps are on (about
    # 12-24)? I recommend yes. - fine". Only the steps of these tiers hold the email (deep = 1-hour, sublst =
    # 10-minute); the 10-second steps and the archive push do not, and while they are off the email names them as
    # not yet available.
    HOLD_TIERS = ('deep', 'sublst')
    TOP_N = 10                                                   # transient candidates listed per Stokes (V first, then I)
    OUT_ROOT = '/lustre/gh/main/exopipe_ops/status_reports'      # <out>/notify/<item>_highlights.html (one small file per hour)
    # The served review pages (two-port server): the registry gives each page's run directory, catalog directory and code.
    REGISTRY = '/lustre/gh/main/phase3/serve/registry.json'
    HUB_URL = 'http://localhost:8765'                            # links as the hub writes them (the reader tunnels to the review host)
    # Gregg 2026-11-14: "I only want V and I deep and 10-min transients in the email, as well as the forced photometry of
    # course." The 10-second and 1-minute pages are not listed.
    PAGES = {('deep', 'V'): 'p8766', ('deep', 'I'): 'p8768',     # (tier, Stokes) -> page id; hub layout of 2026-10-27
             ('10-minute', 'V'): 'p8787', ('10-minute', 'I'): 'p8788'}
    # THE FILTERS OF THE LIST (Gregg 2026-11-14: "Apply the following filters to *all* of these: SNR >7; elevation >35;
    # n_v_epoch (or n_i_epoch for Stokes I) < 90-percentile; beam size and axis ratio both < 1.75. Remove known pulsars
    # from the list. ... Set the bright source allowed sky loss to 5%."). They choose what the EMAIL lists and change no
    # catalog, page or archive. Each is evaluated by the served page's own code (lib/notify/page_rule.py), on top of the
    # page's default filters.
    SNR_MIN = 7.0                    # |S/N| of the detection above this
    ELEVATION_MIN_DEG = 35.0         # elevation of the detection above this, degrees: the exact elevation at its tier floor's
                                     # time (deep: the frame's mid-time; 10-minute: the window's; 1-minute: the middle of the
                                     # block's UTC minute; as ruled 2026-12-19, lib/notify/sources.floor_elevations); without
                                     # one (10-s events; a detection without a position, frame or window time) the page's
                                     # formula at the middle of the LST hour; a forced event without a position fails
    N_EPOCH_MAX_PERCENTILE = 90      # detections of the page's Stokes in the detection's epoch image: at or below this
                                     # percentile breakpoint of the page's slider (the page's population of epoch images)
    SIZE_MAX_BEAMS = 1.75            # Gaussian-fit size below this, in beams
    AXIS_RATIO_MAX = 1.75            # Gaussian-fit major / minor axis ratio below this
    BRIGHT_SKY_LOSS = 0.05           # allowed mean sky loss of the page's bright-source filter, a fraction
    REMOVE_KNOWN_PULSARS = True      # a candidate the page credibly matches to a known pulsar is not listed
    SITE_LAT_DEG = 37.2398           # the pages' site latitude (their elevation formula), for the forced-photometry events
    # Gregg 2026-11-14, a further requirement: "at least half the candodates must be deep in each polarization".
    DEEP_MIN_FRACTION = 0.5          # of the listed candidates of each Stokes, at least this fraction is of the deep tier
    GAL_LAT_BOLD_DEG = 10.0          # Galactic latitude: shown in bold when |b| is below this, degrees
    # Ionosphere quality (Gregg 2026-11-14: "The ionospheric QA is poorly calibrated. Even the best night i have ever seen
    # is listed as 'Moderate (Structured)'"): the email gives each number's percentile among the processed hours instead
    # of Phase 2's fixed-threshold word. The hours' numbers are kept in <out>/notify/<this file>; an hour is read once.
    IONOSPHERE_POPULATION = 'ionosphere_population.json'
    # Forced photometry: the served event lists (events at or above each sample's detection threshold, with the
    # association verdict of each) under paths.SNAPSHOT_REVIEW_ROOT; the run of a tier is the one its hub button serves
    # (serve/registered_pages.json): generation 6 for 10 s and 1 minute (p8775 / p8776 / p8785 / p8786, :778-888), generation 5
    # for 10 minutes and deep (p9120-p9123, :223-330). {generation} = photometry.GENERATIONS of the tag's tier
    # (photometry.CADENCE_TIER; lib/notify/sources.py)
    FORCED_RUN = 'Run_SNAPFORCED_{stokes}{tier}_{generation}'
    FORCED_TIERS = {'deep': 'deep', '10-minute': '10min', '1-minute': '1min', '10-s': '10s'}
    SAMPLES = {'HWJ': 'Hot / Warm Jupiter', '10pc': '10 pc'}     # sample tag of the forced tables -> name in the email
    XM_SAMPLES = {'Hot_Warm_Jupiters': 'HWJ', '10pc': '10pc'}    # prefix of a catalog's xm_best -> sample tag
