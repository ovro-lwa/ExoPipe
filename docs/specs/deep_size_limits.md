# The Stokes V size limits at the deep tier: what is judged again, what waits, and the order of the passes

Since 2026-12-25 a deep Stokes V detection is removed when its fitted size or axis ratio is larger than 99% of the verified
pulsars measured in Stokes I at the same signal-to-noise ratio (S/N), never below 1.5 beams (Gregg 2026-12-22 and 2026-12-25;
`search_detect.SIZE_ENVELOPE_V`). The 456 published Stokes V searches (one per LST hour and band) were made under the former
limits, `size_envelope_deep.json`. They are not searched again for the change. This page says what that leaves open. Code:
`lib/catalog/conform_check.py` (the judging), `lib/catalog/incremental_deep.py` and `lib/catalog/wraps/builder_grouping.py` (the
refusals), `lib/search/size_rule.py` (the limits).

## What the deep pass judges again

The gate ledger of a search records the fitted size, axis ratio and S/N of every detection. The conform check of the deep pass
judges each kept detection of those searches by the present limits from these values and removes the ones over them. On
2026-12-25 that was 180 of 149,229 kept detections, 125 of them served.

## Detections that wait for a full search

The present limits are not narrower everywhere. Below a fitted S/N of about 5 the size limit is wider by up to 0.9 beam and the
axis-ratio limit by up to 1.6 (from S/N 2.5 on). At S/N 8 to 19 the axis-ratio limit is wider by up to 0.24, and at S/N 9 to 11
the size limit by up to 0.07 beam. A detection that the former limits removed there and the present ones would keep is not in the
catalog, and the check cannot add it: the search measures the later tests (structure in the Master, distance to solar-system
bodies, photometry) only after the size test, so the ledger holds no values for them. On 2026-12-25 there were 24,119 such detections in the 456 searches, 12,363 of them at a fitted S/N of 5 or more. Most
fail a later test: in 5 cells searched again, 11 of 263 became detections, all below S/N 5.

They enter when their cell is searched again in full,

    exopipe3 search --tier deep --cells <LST>_<band> --fresh

and an all-nights deep pass follows. **The per-hour chain does not do this.** For each cell it touches, it appends the new night
to the published search (`search --tier deep --epochs <LST>_<date>`) and leaves the earlier nights as they are. The appended night
is searched under the limits of the search it extends, one set of limits per search, so its own detections between the former and
the present limits wait as well. A cell therefore keeps its waiting detections until someone orders the full search.

The conform check counts them in every pass: the line `conform check: the Stokes V size limits ... WAITING: <n> detection(s)` in
the pass's log and in the record of its unit `conform`, and `waiting` in the counts it returns. The number falls to 0 when no
search under the former limits is left.

## The order: all nights first, then single nights

A single-night build adds one night to the state that the last all-nights deep pass wrote, and both must stand on the same
limits. After a change of the limits, **the all-nights deep pass comes before any single-night build**. Two gates hold this:

- the per-hour deep catalog refuses (D-I13) when the all-nights pass it stands on was made under other limits than the configured
  ones, in Stokes I or V;
- the build of a source catalog for one night refuses when the size limits in the all-nights build's record differ from its own
  (`gate input size_rule`).

Until the all-nights pass has run, a per-hour item stops at the first gate. Its deep search and photometry are done by then and stay
published for that pass to read; its later steps wait.
