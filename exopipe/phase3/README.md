# Phase 3 - how to find things and run them

Phase 3 turns the Phase 2 dewarped images (and the Phase 1 10-s snapshots) into co-add masters, residual search frames,
transient detections, catalogues, review pages and archived products, in three tiers: **deep** (1-hour epochs),
**sub-LST** (10-minute windows) and **snapshot** (10-s and 1-min frames). Everything runs through ONE command:

```
exopipe3 --help                     # the steps, in pipeline order
exopipe3 <step> --help              # what it reads, what it writes, how it fails, every flag
exopipe3 config                     # every config section and the file that holds it
exopipe3 config --section <section> # one section: its file:line, units, rulings; L = locked, R = ruled keys
exopipe3 config --step <step>       # every section the step declares (CONFIG), one place
```

## Where things are

| You want to... | Run | Code | Parameters (`config/steps/<step>.py`) |
|---|---|---|---|
| build co-add masters (and LOO masters, V clean, flux scale, PB maps, master catalogue) | `exopipe3 masters` | `steps/masters.py` -> `lib/masters/` | `masters`, `masters_*` |
| compute alignment flows | `exopipe3 flow` | `steps/flow.py` -> `lib/flow/` | `flow` |
| dewarp masters (per LST) | `exopipe3 dewarp` | `steps/dewarp.py` -> `lib/dewarp/` | `dewarp` |
| install rebuilt products into the working tree | `exopipe3 install` | `steps/install.py` -> `lib/install/` | `install` |
| make residual / search frames | `exopipe3 frames` | `steps/frames.py` -> `lib/frames/` | `frames` |
| search for transients | `exopipe3 search` | `steps/search.py` -> `lib/search/` | `search` |
| build candidate catalogues (merge, associate, select, names; snapshot chain) | `exopipe3 catalog` | `steps/catalog.py` -> `lib/catalog/` | `catalog` |
| forced photometry | `exopipe3 forced` | `steps/forced.py` -> `lib/forced/` | `forced`, `fitting` |
| test which cataloged source makes a forced target's events (wide-area burst test, v3) -> `forced_wide_v3.csv` in the 4 tested forced runs (I / V x 10 s / 1 min) | `exopipe3 forced --tier snapshot --stages wide_jobs,wide_search,wide_test,wide_publish` | `lib/forced/wide_stages.py` (spec `docs/specs/forced_wide.md`) | `forced_wide`, `forced_wide_search`, `forced_wide_test` |
| the night-activity table of the astrometry figure | `exopipe3 forced --tier snapshot --stages activity` | `lib/forced/night_activity.py` | `night_activity` |
| light curves | `exopipe3 curves` | `steps/curves.py` -> `lib/curves/` | `curves` |
| review pages / servers | `exopipe3 pages`, `exopipe3 serve` | `steps/pages.py`, `steps/serve.py` -> `lib/pages/`, `lib/serve/` | `pages`, `serve` |
| push to / clean the archive | `exopipe3 archive` | `steps/archive.py` -> `lib/archive/` | `archive` |
| mosaics | `exopipe3 mosaic` | `steps/mosaic.py` -> `lib/mosaic/` | `mosaic` |
| photometry of input samples | `exopipe3 photometry` | `steps/photometry.py` -> `lib/photometry/` | `photometry` |
| follow up a candidate | `exopipe3 followup` | `steps/followup.py` -> `followup/` | `followup` |
| Jupiter reflection program | `exopipe3 jupiter` | `steps/jupiter.py` -> `lib/jupiter/` | `jupiter` |
| check any product's content | `exopipe3 verify <class> <files>` | `steps/verify.py`; tests live with their step | - |
| compare two product roots (parity) | `exopipe3 verify compare ROOT_A ROOT_B --class fits --permitted-diffs F --map M` | `steps/verify.py` -> `core/compare.py` | - |
| see what is done / stale / missing | `exopipe3 status` | `steps/status.py` | - |
| run a step over many cells on many nodes | `exopipe3 run submit --nodes ... -- <step> ...` | `steps/run.py` -> `core/runner.py` | `runner`, site file |
| run several steps per cell in order (a chain), or from a pinned commit | `exopipe3 run submit --chain NAME --items ...`; `--code COMMIT` | `core/runner.py` | `runner.CHAINS`, `runner.CODE_WORKTREES_ROOT` |
| search the Stokes V of a night whose calibration is not that of the installed V co-adds: nothing is subtracted (config `masters_admit.V_OTHER_STATE` 'none'; its products carry VCOADD = 'none'), or it waits for new ones ('wait') | the hour's own chain | `core/v_state.py` | `masters_admit.V_OTHER_STATE` |
| run the Stokes V searches of an hour that waited for a co-add of their own calibration (V-WAIT) | `exopipe3 run waiting` lists the nights; `exopipe3 run submit --chain epoch-v --items waiting:<LST> --nodes ...` | `core/v_state.py`, `lib/masters/v_waiting.py` | `runner.CHAINS` |

`core/` holds what every step shares and nothing else: `exclusions` (the only reader of data_decisions.csv),
`products` (names and standard headers), `astrometry` (position errors), `fitting` (Gaussian / template fits, fitted
positions), `fitsio` (atomic writes, node-local scratch), `validate` (content-test registry), `record` (run records and
resume), `cells` (cell / item-list grammar), `runner` (multi-node jobs), `env` (process environment), `inputs` (the one
resolver of Phase-1 frames - run pins, one frame per integration - and of Phase-2 images; each night's Phase-1 code
version), `injected` (the injected-run guard).

## Rules every step follows

1. **Inputs, outputs and failure modes in `--help`.** The module docstring is the help text.
2. **Every tunable in the config package** (`exopipe/phase3/config/`): the step's sections in `config/steps/<step>.py`,
   the shared ones in `config/shared.py`, each with its unit and ruling. No constants that change results
   inside `steps/` or `lib/`; no `os.environ` switches; no host names (the site file holds them). Overrides:
   `--set section.KEY=V` or one dict entry `--set section.KEY[entry]=V` (a whole dict that omits entries is refused);
   `PROTECTED` keys (config/shared.py: exclusions, production-root guard, ledger, pinned inputs) and each section's
   `PROTECTED_KEYS` cannot be overridden; a key in a section's `RULED` needs `--ruling-for section.KEY=<ledger ID>`
   (checked in clv15/fix_ledger.csv) or a non-production `--out`, and the run record shows the override with its
   authority.
3. **Gates refuse.** A failed gate raises `record.Refusal` (exit 2) with the reason; it never warns and continues.
4. **Every product class has a content test** registered with `@content_test('<class>')`. A unit is done only when
   it wrote at least one output and every output passed. "Wrote 0" is never done (exit 3, recorded). A unit that
   declares its planned outputs (`u.plan(path, cls)`) is done only when each was written and passed or was refused
   by a named gate (`u.refuse_item(path, reason)`); exit 2 only when a unit itself is refused, exit 3 only when every
   unit had no input.
5. **No marker files.** `--resume` trusts the run record only when inputs, admitted nights, code and config are
   unchanged and the outputs pass their tests now.
6. **Exclusions are absolute.** Ask `core.exclusions`; record the admitted night set on every unit that used one.
7. **Scratch is node-local** (`core.fitsio.scratch_dir`); Lustre holds only bulk products.
8. **`--dry-run`** prints the plan (inputs found, outputs, gates) and writes nothing.
9. **Rulings that waive a test are arguments**: `--waive TEST --ruling "<Gregg's words, UTC, ledger ID>"`.
10. **While `paths.PRODUCTION_WRITES` is False** (the refactor window) no step writes under a production root, except the
    RULED narrow cutover allowance `paths.PRODUCTION_WRITES_ALLOWED` (R-GREGG-20261118-CUTOVER-ALLOWANCE-HYBRID-MOSAIC-V5,
    PROTECTED): each named step or push class (`hybrid`, `mosaic:v5`, `archive:hybrid`, `archive:mosaic_v5`)
    writes only under the roots it maps to there, never under `paths.OPS_ROOT` or `paths.CLV15_ROOT`, and never in an injected
    run. A step of the per-hour chain `runner.CHAINS['epoch']` (deep and 10-minute tiers, run as the chain runs it, with
    `--epochs`) carries the key `<step>:<tier>:epoch` (`cli._perhour_key`;
    R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED): each key enters the allowance in its own
    pull request once its check passes, and under `paths.OPS_ROOT` only an exact file of
    `paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES` opens (PROTECTED; never `paths.CLV15_ROOT`, data_decisions.csv or the fix
    ledger). Every other run - a whole-cell run, `--parity`, injected, the 10-second tier - has no key; parity
    runs pass `--out` to their own root and `--parity`, which refuses (PermissionError) every write outside `--out`,
    `--work`, /tmp and /dev/null in the step and in every Python subprocess it starts (`core/guard.py`,
    `core/parity_sitecustomize/`; /dev/shm and the host's site SCRATCH_ROOT are also allowed).
11. **American English** in new text - comments, docstrings, `--help`, messages, docs (catalog, color, center, gray,
    meter, analyze; CLAUDE.md 8b, Gregg 2026-10-14). Existing text is converted only where it is edited for another
    reason, and never inside a string that matches production output (log lines, engine messages a gate greps).
12. **An injected run writes no production product** (`core/injected.py`): `search --inject`, the common flag
    `--injected` (any step run on synthetic data) or an inherited `EXOPIPE3_INJECTED` makes the run injected - it needs
    an explicit scratch `--out` of its own, runs with `paths.PRODUCTION_WRITES` False, under the INJECTED-RUN GUARD (writes
    only under `--out`, `--work`, scratch, /tmp) in every Python process; every destination flag of the step must be
    scratch; the production writers (archive tree, photometry root, served run, data_decisions.csv) refuse it by name, and
    `serve` / `jupiter serve` refuse it outright. Its records carry `injected` and a start record
    (`<out>/_records/_injected/`): an ordinary run refuses that `--out` (no resume across the line) and every source flag
    naming its products. `exopipe3 run` is never injected itself: `run submit --injected`, from an ordinary shell, forwards
    the flag to every step command.

## Writing a step (for maintainers)

```python
"""exopipe3 <name> - one line.

Inputs:  ...
Outputs: ... (product classes: ...)
Failure modes: ... (exit 2 = refused, with the gate named)
"""
SUMMARY = '...'
TIERS = ('deep', 'sublst')          # or None
SELECTORS = ('tier', 'cells')       # flags cli.py adds
CONFIG = ('search', 'fitting')      # config sections it reads: its resume hash + `exopipe3 config --step`
WRITES = True

def add_arguments(p): ...           # step-specific flags only
def default_out(args): ...          # production root from config
def run(args, run):                 # one `with run.unit(name) as u:` per cell/LST/batch
    ...
```
