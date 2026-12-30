"""Run records, fingerprints and resume decisions - the replacement for every `.done` marker.

Every step invocation is a ``Run``; every unit of work inside it (a cell, an LST, a frame batch) is a
``UnitRecord`` written atomically to ``<out>/_records/<step>/<unit>.json`` when the unit ends. A record holds:
the command line, code fingerprint (sha1 of every exopipe source file the step imported, and of every in-place script it
ran as a child: inplace_script), config hash and overrides,
host and cores, inputs with fingerprints, the admitted night set (exclusion state), outputs with their product class,
every content test with its value, refusals and waivers; each night's Phase-1 code version behind its Phase-1 / Phase-2
inputs ('phase1_code', core/inputs.phase1_code_of); and 'injected' when the run carries synthetic sources (core/injected.py).

Rules (CLAUDE.md 3, 4b; architecture 11.1; DESIGN 11.5):
- A unit is ``done`` only when it wrote at least one output and EVERY output passed its content test.
- A unit that declares its PLANNED outputs (``u.plan(path, cls)``) is done only when every planned output was written
  and passed, or a recorded item refusal names it (``u.refuse_item(path, reason)``: one image, band or window refused
  by a named gate while the unit completes). A planned output neither written nor refused is an error (exit 1); a unit
  whose every planned item was refused is refused (exit 2).
- "wrote 0" is never done: a unit with nothing to do ends ``no-input`` with a reason (exit 3).
- A unit whose work a later run does, once something it needs is installed, ends ``waiting`` with a reason (``Waiting``).
- A gate refuses (``Refusal``, exit 2); it never warns and continues.
- A unit that ran an outside program in another version than the reviewed one (config/outside_code_pins.json) is refused,
  whatever it wrote (core/outside_code.py).
- Exit code of a run: 1 if any unit errored, else 2 if any unit was refused, else 3 only when EVERY unit had no input or
  waits, else 0 (every unit done, skipped as valid, waiting, or recorded no-input).
- ``--resume`` skips a unit only when its record says done AND its inputs, admitted nights, code and config are
  unchanged AND every output still passes its content test now (``resume_check``). There are no marker files.
- Input identity: a FITS input is identified by its data digest (DATASUM) and processing cards (COADDOP, FLUXBAKE,
  FLUXVER, MDWARP, CONSTDIG, PBVER, NCOADD) read from the primary header; mtime is never identity when a digest
  exists. A record written from a dirty tree (commit '<sha>-dirty') is never resumed.
"""
import getpass
import hashlib
import json
import os
import socket
import sys
import time
import traceback

RECORD_VERSION = 2          # 2: FITS identity cards in input fingerprints, planned outputs, item refusals

FITS_SUFFIXES = ('.fits', '.fit', '.fts')
# Primary-header cards that identify a FITS input beside its data digest (DESIGN 11.5; critique_rulings 6.1-6.2):
# the co-add operator, flux bake and its version, master dewarp, constituent digest, PB version, constituents.
FITS_PROCESSING_CARDS = ('COADDOP', 'FLUXBAKE', 'FLUXVER', 'MDWARP', 'CONSTDIG', 'PBVER', 'NCOADD')


class Refusal(Exception):
    """A gate refused. Exit code 2. The message is the reason recorded."""


class RefusedUntouched(Refusal):
    """A refusal before the unit changed anything, of work an earlier run may have finished ("already searched"). What a
    done record of the unit describes is as it was, so that record stays (UnitRecord._write_outcome); the run summary, the
    step outcome and the exit code carry the refusal."""


class NoInput(Exception):
    """Nothing to do for this unit (explicit, recorded). Exit code 3. Never a done state."""


class Waiting(Exception):
    """The unit's work can be done later, once something it needs is installed (core/v_state.py: a Stokes V co-add of the night's
    calibration). Status 'waiting': not done, not refused, not an error. Exit code 0 beside done units, else 3."""


EXIT_DONE, EXIT_ERROR, EXIT_REFUSED, EXIT_NO_INPUT = 0, 1, 2, 3

# ---- cells an earlier step of the same chain item refused (core/runner.py, runner.CELL_REFUSAL_CHAINS) ---------------
# The runner hands every later step (and, through --after, the dependent job's items) the item's refused cells in this
# variable: a JSON list of {'cell', 'subband', 'step', 'code'}. The unit framework refuses every unit whose meta names a
# refused cell (and, when the refusal names a subband, that subband or no subband: a unit of the whole cell covers it),
# with code UPSTREAM-REFUSED naming the step that refused it - no later step processes it. A step's unit loop asks
# before it opens a unit: `if run.upstream_refused(name, **meta): continue` records the refused unit without opening it.
# A unit of a refused cell opened without that guard refuses the whole step (UpstreamRefused): never processed.
UPSTREAM_ENV = 'EXOPIPE3_UPSTREAM_REFUSED'
UPSTREAM_CODE = 'UPSTREAM-REFUSED'


class SpaceRefused(Refusal):
    """The space gate (core/space.Gate, set by cli.main) refused before a unit: the unit is refused, its earlier record
    with status done stays (Run.unit), and the step stops."""


class UpstreamRefused(Refusal):
    """A unit of an upstream-refused cell opened without the guard (Run.upstream_refused): it stops the step (a run-level
    refusal, so the runner stops the chain item) instead of letting the unit run."""


def upstream_refusals(env=None):
    """The refused cells the runner handed this process ([] when none). A value that does not parse refuses the run: the
    step never runs without the list it was given."""
    raw = (os.environ if env is None else env).get(UPSTREAM_ENV)
    if not raw:
        return []
    try:
        out = json.loads(raw)
        if not isinstance(out, list) or not all(isinstance(e, dict) and e.get('cell') for e in out):
            raise ValueError('not a list of {cell, subband, step, code}')
    except ValueError as e:
        raise Refusal(f'{UPSTREAM_CODE}: {UPSTREAM_ENV} is not readable ({e}): the cells an earlier step refused are unknown')
    return out


def _as_set(v):
    return {str(x) for x in v} if isinstance(v, (list, tuple, set)) else ({str(v)} if v not in (None, '') else set())


def upstream_hit(meta, refused):
    """The first refusal in ``refused`` that covers a unit of this meta, or None: the unit's 'cell' is the refused cell,
    and the refusal names no subband, or the unit names that subband or none. A unit of many cells (meta 'cells': a
    shard, a run-wide stage) is not one cell's unit and is not covered; such a step reads the list itself if it must."""
    cells = _as_set((meta or {}).get('cell'))
    if not cells:
        return None
    sbs = _as_set((meta or {}).get('subband'))
    for e in refused or ():
        if str(e['cell']) in cells and (not e.get('subband') or not sbs or str(e['subband']) in sbs):
            return e
    return None


def upstream_reason(e):
    pair = f"{e['cell']}" + (f" {e['subband']}" if e.get('subband') else '')
    return (f"{UPSTREAM_CODE}: {pair} was refused by {e.get('step') or 'an earlier step'} "
            f"[{e.get('code') or 'no code named'}] earlier in this chain item; no later step processes it")


def utcnow():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _fits_value(text):
    """Value of a FITS header card (the text after '= '): str, bool, int or float (raw text when unparseable)."""
    t = text.strip()
    if t.startswith("'"):
        out, i = [], 1
        while i < len(t):
            if t[i] == "'":
                if t[i + 1:i + 2] == "'":
                    out.append("'")
                    i += 2
                    continue
                break
            out.append(t[i])
            i += 1
        return ''.join(out).rstrip()
    v = t.split('/', 1)[0].strip()
    if v in ('T', 'F'):
        return v == 'T'
    for conv in (int, lambda x: float(x.replace('D', 'E'))):
        try:
            return conv(v)
        except ValueError:
            pass
    return v


def fits_primary_cards(path, max_blocks=400, continued=False):
    """Cards of the PRIMARY header of a FITS file, read header-only (2880-byte blocks up to END; no astropy, no
    data read). {} for a file that does not start with SIMPLE. The first value of a repeated keyword is kept.
    ``continued``: a string value continued over CONTINUE cards (the FITS long-string convention astropy writes for a string
    over 68 characters, e.g. a deep frame's PRODNAME) is read whole; without it the value is its first card's, ending in '&'
    (unchanged for the callers that do not ask)."""
    cards = {}
    pending = None              # the key whose string value ended in '&' on the card before (continued=True)
    with open(path, 'rb') as f:
        for n in range(max_blocks):
            blk = f.read(2880)
            if len(blk) < 2880 or (n == 0 and not blk.startswith(b'SIMPLE')):
                return cards if n else {}
            for i in range(0, 2880, 80):
                card = blk[i:i + 80].decode('ascii', 'replace')
                key = card[:8].strip()
                if key == 'END':
                    return cards
                if continued:
                    if pending and key == 'CONTINUE' and card[8:].lstrip().startswith("'"):
                        cards[pending] = cards[pending][:-1] + _fits_value(card[8:])
                        if not cards[pending].endswith('&'):
                            pending = None
                        continue
                    pending = None
                if card[8:10] == '= ' and key not in cards:
                    cards[key] = _fits_value(card[10:])
                    if continued and card[10:].lstrip().startswith("'") and cards[key].endswith('&'):
                        pending = key
    return cards


def fits_identity(path):
    """{'datasum': ..., 'cards': {...}} of a FITS file from its primary header: DATASUM (the data digest written at
    write time; omitted when absent, or '0' on a primary HDU without data) and the processing cards present."""
    try:
        cards = fits_primary_cards(path)
    except OSError:
        return {}
    out = {'cards': {k: cards[k] for k in FITS_PROCESSING_CARDS if k in cards}}
    ds = cards.get('DATASUM')
    if ds not in (None, '') and not (str(ds).strip() == '0' and cards.get('NAXIS', 0) == 0):
        out['datasum'] = str(ds).strip()
    return out


def fingerprint(path, hash_limit_bytes=16 * 2 ** 20):
    """Identity of an input file: size + mtime (ns) for all files, plus sha1 of the bytes for files up to
    ``hash_limit_bytes`` (CSV tables, small FITS). A FITS file (.fits/.fit/.fts) also carries its DATASUM and the
    processing cards of its primary header (``fits_identity``: a cheap header-only read), so a large FITS input is
    identified by its data digest, never by its modification time."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return {'missing': True}
    fp = {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
    if not os.path.isfile(path):
        return fp
    if st.st_size <= hash_limit_bytes:
        h = hashlib.sha1()
        with open(path, 'rb') as f:
            for blk in iter(lambda: f.read(1 << 20), b''):
                h.update(blk)
        fp['sha1'] = h.hexdigest()
    if path.lower().endswith(FITS_SUFFIXES):
        fp.update(fits_identity(path))
    return fp


def same_fingerprint(a, b):
    """Two fingerprints describe the same content.

    - sha1 of the bytes decides when both have one;
    - else a FITS data digest (DATASUM) decides when either has one: equal only when both carry the same DATASUM, the
      same processing cards and the same size - modification time is never identity when a digest exists;
    - else size + mtime."""
    if a.get('missing') or b.get('missing'):
        return False
    if 'sha1' in a and 'sha1' in b:
        return a['sha1'] == b['sha1']
    if 'datasum' in a or 'datasum' in b:
        return (a.get('datasum') == b.get('datasum') and (a.get('cards') or {}) == (b.get('cards') or {})
                and a.get('size') == b.get('size'))
    return a.get('size') == b.get('size') and a.get('mtime_ns') == b.get('mtime_ns')


def _legacy_roots():
    try:
        from exopipe.phase3.config import CFG
        return tuple(r.rstrip('/') + '/' for r in CFG.site.LEGACY_CODE_ROOTS)
    except Exception:
        return ()


_CODE_RAN = {}          # abs source path -> [sha1[:12] of each distinct source this process executed (import, reload)]
_CODE_SEEN = {}         # module name -> sha1[:12] when first fingerprinted: modules executed before this module existed


def _sha12(path):
    with open(path, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()[:12]


def _audit(event, args):
    """Audit hook (Python 3.8+): a module's source is hashed when its code is executed - its import or a reload - so a
    record names the code the process ran, whenever the record is written (2026-10-15 review: modules imported inside a
    unit, e.g. the in-place co-add, were hashed at the unit's end, after a possible edit). Never raises."""
    if event != 'exec':
        return
    try:
        co = args[0]
        f = getattr(co, 'co_filename', None)
        if f and f.endswith('.py') and getattr(co, 'co_name', None) == '<module>':
            seen = _CODE_RAN.setdefault(os.path.abspath(f), [])
            h = _sha12(f)
            if h not in seen:
                seen.append(h)
    except Exception:                       # noqa: BLE001 - an audit hook must not break the event it observes
        pass


def ran_hash(hashes):
    """The one hash a record names for a file this process executed: its hash, or 'mixed:h1,h2' when it executed more
    than one version (a reload after an edit, a re-import) - a value no file matches, so --resume re-runs the unit
    (2026-10-15 second review: the last version used to win)."""
    hs = list(dict.fromkeys(x for h in hashes for x in (h[6:].split(',') if h.startswith('mixed:') else [h])))
    return hs[0] if len(hs) == 1 else 'mixed:' + ','.join(hs)


if hasattr(sys, 'addaudithook'):
    sys.addaudithook(_audit)


# ---- in-place scripts run as child processes ----------------------------------------------------------------------
# The audit hook sees only code this process executes. A script it STARTS as a child - a clv15 / exopipe_ops script run in
# place (core.legacy.run, a bash script, a server) - is hashed here, by the one resolver of such a path: inplace_script,
# called with the path the child is given just before the child starts (core.legacy.run does it for every script it runs).
# Its hash joins _CODE_RAN beside the modules' (a script resolved again in another version becomes 'mixed:', as a reloaded
# module), and code_fingerprint names it in the record's 'code' under its script_key ('script:clv15/phase3_sublst_stack.py';
# code_files: the file); code_current resolves that key again (script_file) and refuses a changed script as a changed module.
SCRIPT_KEY = 'script:'
_SCRIPTS = {}           # abs path of an in-place script this process resolved for a child -> its key in a record's 'code'


def _package_dir():
    """This process's exopipe package directory (<checkout>/exopipe)."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def script_key(path):
    """The name a record gives the in-place script at absolute ``path``, so that script_file can resolve it again as the
    process that reads the record would:
    - a file of this package: SCRIPT_KEY + its dotted module name ('script:exopipe.phase3.lib.serve.app_probe'), resolved
      through the import system, as a module;
    - a file under a site LEGACY_CODE_ROOTS root: SCRIPT_KEY + '<root name>/<path under it>' ('script:clv15/
      phase3_sublst_stack.py', 'script:exopipe_ops/sublst_run_lst_nocat.sh'; the name core.env.legacy_root takes, the
      root's last path component);
    - anything else: SCRIPT_KEY + the absolute path."""
    pkg = _package_dir()
    if path.startswith(pkg + '/') and path.endswith('.py'):
        parts = ['exopipe'] + path[len(pkg) + 1:-3].split('/')
        if all(x.isidentifier() for x in parts):
            return SCRIPT_KEY + '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
    hits = [r for r in _legacy_roots() if path.startswith(r)]
    if hits:
        r = max(hits, key=len)
        return SCRIPT_KEY + os.path.basename(r.rstrip('/')) + '/' + path[len(r):]
    return SCRIPT_KEY + path


def script_file(key):
    """The file a record's in-place script key (script_key) names, as THIS process would run it - None when it cannot be
    resolved here (a legacy root this site does not list, a module the import system does not find): 'script:/<abs path>'
    the recorded path, 'script:<root>/<path>' under core.env.legacy_root(<root>), 'script:<dotted name>' where the import
    system finds that module now (module_file). So another checkout of the same code resumes, other code never does
    (code_current, as for a module)."""
    rest = key[len(SCRIPT_KEY):]
    if rest.startswith('/'):
        return rest
    if '/' not in rest:
        return module_file(rest)
    name, _, rel = rest.partition('/')
    from exopipe.phase3.core import env
    try:
        return os.path.join(env.legacy_root(name), rel)
    except KeyError:
        return None


def inplace_script(path, cwd=None):
    """THE resolver of an in-place script this process runs as a child (a clv15 / exopipe_ops script, a bash script, a
    server): returns ``path`` unchanged - the caller's argv stays byte-identical - after hashing the file (sha1[:12], as the
    audit hook) into this process's code fingerprint, so every record written from now on names it (code_fingerprint:
    'code' key script_key(path)) and --resume re-runs a unit whose script changed (code_current). Call it once per launch,
    with the path as the child gets it (``cwd``: the child's working directory, for a relative path). A second resolution
    of the same file in another version makes its recorded hash 'mixed:<h1>,<h2>' (never resumed). In a child started by
    core.legacy.run the hash also joins that child's fingerprint (parity_sitecustomize), which the parent records in the
    unit's meta.legacy_code. A path that is not a readable file is left to the caller (its own refusal text): nothing is
    recorded and nothing is raised here."""
    try:
        p = os.path.abspath(os.path.join(os.fspath(cwd), os.fspath(path)) if cwd else os.fspath(path))
        if not os.path.isfile(p):
            return path
        h = _sha12(p)
    except (OSError, TypeError, ValueError):
        return path
    seen = _CODE_RAN.setdefault(p, [])
    if h not in seen:
        seen.append(h)
    if p not in _SCRIPTS:
        _SCRIPTS[p] = script_key(p)
    note = getattr(sys, '_exopipe3_fp_script', None)     # set by parity_sitecustomize in a core.legacy.run child
    if note is not None:
        try:
            note(p)
        except Exception:                   # noqa: BLE001 - the child's fingerprint is best effort; the launch goes on
            pass
    return path


def argv_script(argv):
    """The script a command line runs: the first argument after the interpreter (argv[0]) and its options, read as
    parity_sitecustomize's _fp_main_script reads /proc/self/cmdline ('-W' / '-X' / '-Q' take a value; every other '-...'
    is a flag) - so ['python', '-u', 'server.py', ...] (a --restart reuses a server's /proc cmdline) names server.py. None
    for '-c', '-m' and '-' (stdin): no script file."""
    i = 1
    while i < len(argv):
        a = str(argv[i])
        if a in ('-c', '-m', '-'):
            return None
        if a in ('-W', '-X', '-Q'):
            i += 2
            continue
        if a.startswith('-'):
            i += 1
            continue
        return a
    return None


def inplace_argv(argv, cwd=None):
    """inplace_script on the script of the command line ``argv`` (argv_script; ``cwd`` the child's working directory):
    for a launcher that gets a whole command line (a server). Returns ``argv`` unchanged."""
    s = argv_script(argv)
    if s is not None:
        inplace_script(s, cwd=cwd)
    return argv


def module_file(name):
    """The source file of module ``name``: the imported module's __file__, else where the import system finds it now
    (resume_check and status --stale compare every recorded module, imported in this process or not)."""
    import importlib.util
    m = sys.modules.get(name)
    f = getattr(m, '__file__', None) if m else None
    if f:
        return f
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError):
        return None
    return getattr(spec, 'origin', None) if spec else None


def code_fingerprint(changed=None, files=None):
    """sha1 of every source file the unit imported from exopipe AND from the legacy code roots (clv15, exopipe_ops)
    called in place during the refactor window - the code that produced this unit (DESIGN 11.5). A module's hash is the
    one taken when this process executed its code (the audit hook above: import time, and again at a reload); a module
    executed before this module was imported is hashed the first time it is fingerprinted (Run() does it at the start).
    So a file edited during a long run keeps the hash of what the run executed, and --resume re-runs the unit. Every
    in-place script this process resolved for a child (inplace_script) is named too, under its script_key, with the hash
    taken when it was resolved.
    ``changed`` (a dict), when given, receives {module: sha1 on disk now ('missing' when gone)} for every file edited since
    it was executed; ``files`` (a dict) receives {module: absolute source path} (2026-10-15: the deep catalogue replay's
    records hashed two config files edited 6 min after the run had loaded them)."""
    out = {}
    roots = _legacy_roots()
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, '__file__', None)
        if not (name.startswith('exopipe') or (f and roots and os.path.abspath(f).startswith(roots))):
            continue
        if not (f and f.endswith('.py')):
            continue
        af = os.path.abspath(f)
        now = _sha12(af) if os.path.exists(af) else None
        ran = ran_hash(_CODE_RAN[af]) if _CODE_RAN.get(af) else None
        if ran is None:
            ran = _CODE_SEEN.setdefault(name, now) if now is not None else _CODE_SEEN.get(name)
        if ran is None:
            continue
        out[name] = ran
        if files is not None:
            files[name] = af
        if changed is not None and now != ran:
            changed[name] = now or 'missing'
    for af, key in list(_SCRIPTS.items()):      # in-place scripts this process ran as children (inplace_script)
        hs = _CODE_RAN.get(af)
        if not hs:
            continue
        try:
            now = _sha12(af) if os.path.isfile(af) else None
        except OSError:
            now = None
        ran = ran_hash(hs)
        out[key] = ran
        if files is not None:
            files[key] = af
        if changed is not None and now != ran:
            changed[key] = now or 'missing'
    return out


def code_current(rec):
    """(ok, why) of the code a record names, as THIS process would run it - the one rule of --resume, the deep catalogue
    chain's --resume and status --stale. Every recorded module is resolved as this process imports it (module_file: its
    module, else the import system; for a synthetic module the import system cannot find - a wrap patch - the recorded
    file): its source must have the recorded hash. A module that cannot be found, a recorded file that is gone, or a
    'mixed:' hash (the run executed more than one version) is not current. An in-place script the process ran as a child
    (a 'script:' key, inplace_script; a shell script included) is resolved again by script_file and must have the
    recorded hash, as a module. Every in-place child's file
    (meta.legacy_code: absolute paths of the shared legacy roots) must have its recorded hash. The recorded path itself is
    never trusted for an importable module: another checkout of the same code resumes, other code never does (2026-10-15
    second review)."""
    files = rec.get('code_files') or {}
    for mod, h in (rec.get('code') or {}).items():
        if str(h).startswith('mixed:'):
            return False, f'code changed during the run that made the unit: {mod} ({h})'
        if mod.startswith(SCRIPT_KEY):          # an in-place script run as a child (inplace_script), .sh included
            f = script_file(mod)
            if not f or not os.path.isfile(f):
                return False, f'code not found now: {mod}'
            if _sha12(f) != h:
                return False, f'code changed: {mod}'
            continue
        f = module_file(mod) or files.get(mod)
        if not f:
            return False, f'code not found now: {mod}'
        if not f.endswith('.py'):
            continue
        if not os.path.exists(f) or _sha12(f) != h:
            return False, f'code changed: {mod}'
    for f, h in ((rec.get('meta') or {}).get('legacy_code') or {}).items():   # code of in-place children (core/legacy)
        if str(h).startswith('mixed:'):
            return False, f'child code changed during the run: {f} ({h})'
        try:
            cur = _sha12(f)
        except OSError:
            return False, f'child code missing: {f}'
        if cur != str(h)[:12]:
            return False, f'child code changed: {f}'
    return True, ''


def git_commit(path):
    import subprocess
    try:
        c = subprocess.run(['git', '-C', path, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                           timeout=10).stdout.strip()
        d = subprocess.run(['git', '-C', path, 'status', '--porcelain', '--untracked-files=no'],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        return c + ('-dirty' if d else '')
    except Exception:
        return 'unknown'


# The tags of the code trees a step runs, exported by check_code_identity for every descendant (code_tags_value): the step
# process (pid and start time) and {real path of the tree: its `git rev-parse --short HEAD`}. A child whose own resolution
# failed (production's phase2_config keeps 'clv15' when its 10 s `git rev-parse` times out under Lustre load: the 10h
# 2026-12-08 55 MHz V stack child, 2026-12-20) takes its tree's tag from here - under GITTAG_FALLBACK 'refuse' only, only
# from a step process it descends from, and only when the tag is an abbreviation of the commit that tree's HEAD names, read
# from the .git files (core/parity_sitecustomize/sitecustomize.py _gt_step_tag; the name is kept equal there by
# tests/test_b30_child_no_fork.py). cli.main removes an inherited value before any step runs: a step's descendants see only
# the tags that step resolved.
GITTAG_TREES_ENV = 'EXOPIPE3_GITTAG_TREES'
GIT_DEADLINE_S = 120        # every tree's resolution at step start together: concurrently, from one start (_tree_tags)
GIT_TIMEOUT_S = 60          # per attempt, within the deadline (production's own resolution allows 10 s)
GIT_ATTEMPTS = 3            # attempts when git did not answer (a timeout, a fork that failed); an answer is never retried
GIT_RETRY_PAUSE_S = 5
# After a git that did not answer is killed, the wait for it to end. A git in uninterruptible sleep (D state: a stalled
# Lustre read) does not end when killed: it is left to the kernel and the attempt has failed, so a step start waits at most
# about GIT_DEADLINE_S + 2 * GIT_KILL_WAIT_S for its trees, whatever git does.
GIT_KILL_WAIT_S = 5


def _git_run(argv, timeout):
    """(returncode, stdout, stderr) of ``argv``; subprocess.TimeoutExpired when it does not answer within ``timeout`` s -
    it is then killed and waited for at most GIT_KILL_WAIT_S (never without end: subprocess.run waits for a killed child
    however long it takes to die)."""
    import subprocess
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        try:
            p.communicate(timeout=GIT_KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            pass                        # D state: left to the kernel
        raise
    return p.returncode, out, err


def tree_tag(root, deadline=None):
    """(tag, '') when the code tree ``root`` names a commit of its own - tag = `git rev-parse --short HEAD` there, byte for
    byte what production's phase2_config._resolve_gittag stamps in that tree - else ('', why not): `git -C root rev-parse
    --show-toplevel --short HEAD` must succeed, give a hex commit, and give ``root`` itself as the top of the checkout - a
    tree inside another repository (an export or a copy under exopipe_ops) would get that repository's commit, which does
    not identify the code. A git that does not answer (GIT_TIMEOUT_S, or a fork that fails) is asked again, GIT_ATTEMPTS in
    all, until ``deadline`` (time.monotonic(); default GIT_DEADLINE_S from now); an answer, a refusal included, is final."""
    import re
    import subprocess
    if deadline is None:
        deadline = time.monotonic() + GIT_DEADLINE_S
    last = 'no time left'
    for attempt in range(1, GIT_ATTEMPTS + 1):
        left = deadline - time.monotonic()
        if left <= 0:
            return '', f'git rev-parse failed ({last}; {attempt - 1} attempt(s), deadline {GIT_DEADLINE_S} s)'
        try:
            rc, so, se = _git_run(['git', '-C', root, 'rev-parse', '--show-toplevel', '--short', 'HEAD'],
                                  min(GIT_TIMEOUT_S, left))
            break
        except (OSError, subprocess.SubprocessError) as e:
            last = str(e)
            if attempt == GIT_ATTEMPTS:
                return '', f'git rev-parse failed ({e}; {GIT_ATTEMPTS} attempts)'
            time.sleep(max(0.0, min(GIT_RETRY_PAUSE_S, deadline - time.monotonic())))
    if rc != 0:
        return '', f'git rev-parse failed ({(se.strip().splitlines() or ["exit %d" % rc])[0][:200]})'
    lines = so.strip().splitlines()
    if len(lines) != 2 or not re.match(r'^[0-9a-f]{7,40}$', lines[1].strip()):
        return '', f'git rev-parse gave no commit ({so.strip()[:200]!r})'
    if os.path.realpath(lines[0].strip()) != os.path.realpath(root):
        return '', f'not a checkout of its own: inside the git repository {lines[0].strip()}'
    return lines[1].strip(), ''


def _tree_problem(root):
    """Why the code tree ``root`` names no commit of its own ('' = it does; tree_tag)."""
    return tree_tag(root)[1]


def _tree_tags(roots):
    """{root: tree_tag(root)} of every root, resolved concurrently within one deadline (GIT_DEADLINE_S from now); a tree
    whose resolution has not ended 2 * GIT_KILL_WAIT_S after the deadline (its git left in D state) is reported
    unresolved: the call returns then at the latest, however many trees are stuck."""
    import threading
    deadline = time.monotonic() + GIT_DEADLINE_S
    got = {}

    def one(r):
        try:
            got[r] = tree_tag(r, deadline)
        except Exception as e:                 # noqa: BLE001 - the tree's problem, reported by the check
            got[r] = ('', f'git rev-parse failed ({e!r})')
    ts = [threading.Thread(target=one, args=(r,), name=f'tree_tag {r}', daemon=True) for r in roots]
    for t in ts:
        t.start()
    end = deadline + 2 * GIT_KILL_WAIT_S        # one end for every join (a killed git's wait included), not a grace each
    for t in ts:
        t.join(max(0.0, end - time.monotonic()))
    return {r: got.get(r) or ('', f'git rev-parse did not end within the {GIT_DEADLINE_S} s deadline') for r in roots}


def code_identity():
    """(problems, tags). problems: the code trees a step runs whose commit cannot be read ([] = every one names its commit):
    this package - the GITTAG this process stamps (phase2_config.PIPELINE_GITTAG; its static fallback 'clv15' when `git
    rev-parse` fails) and its tree's own checkout - and each site LEGACY_CODE_ROOTS tree that exists (production modules run
    in place stamp GITTAG from their own tree). Causes: not a git checkout (an export, or a copy inside another repository),
    or git refuses the tree for this user - 'detected dubious ownership' when user pipeline runs a package tree owned by gh (git
    >= 2.35.2; the legacy trees are named to git by core/env.trust_code_roots): use a checkout of that user. tags: {real path: tag} of
    each of these trees that names its commit (tree_tag; the trees resolved together, _tree_tags)."""
    import re
    from exopipe.common import phase2_config
    from exopipe.phase3.config import CFG
    out, tags = [], {}
    g = str(phase2_config.PIPELINE_GITTAG)
    pkg = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(phase2_config.__file__))))
    legacy = [r for r in CFG.site.LEGACY_CODE_ROOTS if os.path.isdir(r)]
    res = _tree_tags(list(dict.fromkeys([pkg] + legacy)))
    tag, why = res[pkg]
    if why or not re.match(r'^[0-9a-f]{7,40}$', g):
        out.append(f'{pkg}: GITTAG would be {g!r}' + (f'; {why}' if why else ''))
    if not why:
        tags[os.path.realpath(pkg)] = tag
    for root in legacy:
        tag, why = res[root]
        if why:
            out.append(f'{root}: {why}')
        else:
            tags[os.path.realpath(root)] = tag
    return out, tags


def code_identity_problems():
    """The problems of code_identity()."""
    return code_identity()[0]


def proc_start(pid):
    """The start time of process ``pid`` (/proc/<pid>/stat field 22, clock ticks since boot, as text), '' when unreadable:
    with the pid it names one process, never a later one that reuses the pid."""
    try:
        with open(f'/proc/{pid}/stat', 'rb') as f:
            s = f.read().decode('ascii', 'replace')
        return s[s.rindex(')') + 2:].split()[19]
    except (OSError, ValueError, IndexError):
        return ''


def code_tags_value(tags):
    """The GITTAG_TREES_ENV value of this process: {'pid': its pid, 'start': proc_start, 'trees': ``tags``} (JSON). A child
    takes a tag only when that process is its ancestor."""
    return json.dumps({'pid': os.getpid(), 'start': proc_start(os.getpid()), 'trees': tags}, sort_keys=True)


def check_code_identity():
    """B-30 site GITTAG_FALLBACK, at step start: cli.main calls it after the run record opens and before the step's run()
    - no unit started, no product written; the run summary records the refusal. The step refuses (under 'fallback',
    production's behavior, it is counted once) when code_identity_problems() is not empty. Once per process because the
    code identity is fixed at import; a check at each header write would refuse after the product's pixels were on disk.
    A child process (core.legacy.run, a spawned worker) resolves GITTAG again through production's phase2_config, whose 10 s
    timeout falls back to 'clv15' on a transient stall; the child's check (core/parity_sitecustomize/sitecustomize.py)
    refuses that value, unless this process resolved the tag of the child's code tree here: the tags of every tree that
    names its commit go to every descendant in GITTAG_TREES_ENV (code_tags_value, replacing any value this process had), and
    the child takes its tree's tag only from this process, its ancestor, and only when it abbreviates the commit that tree's
    HEAD names."""
    bad, tags = code_identity()
    if tags:
        os.environ[GITTAG_TREES_ENV] = code_tags_value(tags)
    else:
        os.environ.pop(GITTAG_TREES_ENV, None)
    if bad:
        from exopipe.phase3.core import fallback
        fallback.site('fallbacks.GITTAG_FALLBACK', 'code tree(s) whose commit cannot be read, so products would carry no '
                      'commit: ' + '; '.join(bad))


def unruled_overrides(rec):
    """The overrides of RULED keys in a run record that carry no ledger ruling (allowed only into a non-production
    --out). install and serve refuse a product whose record lists any (DESIGN 11.4)."""
    return [o for o in (rec.get('ruled_overrides') or []) if not str(o.get('authority') or '').startswith('ruling:')]


def injected(rec):
    """Why the run that wrote record ``rec`` was an injected run (core/injected.py), or '' - a consumer refuses such a
    product: its data carry synthetic sources."""
    return str((rec or {}).get('injected') or '')


INJECTED_DIR = '_injected'      # <out>/_records/_injected/<run_id>.json: an injected run's START record (core/injected.py)


def mark_injected(run):
    """Write the injected run's start record <out>/_records/_injected/<run_id>.json before the step writes anything (cli): the
    products under --out carry synthetic sources, so an ordinary run refuses this --out and every source under it
    (injected_runs; core/injected.check_flags) and never resumes its units (resume_check). One directory listing finds it -
    never a scan of the run summaries. Nothing for an ordinary run, a dry run or a step that keeps no records."""
    if not getattr(run, 'injected', '') or run.dry_run or getattr(run, 'no_records', False):
        return None
    p = os.path.join(run.out_root, '_records', INJECTED_DIR, f'{run.run_id}.json')
    atomic_write_json(p, {'run_id': run.run_id, 'step': run.step, 'argv': run.argv, 'injected': run.injected,
                          'host': run.host, 'pid': run.pid, 'user': getpass.getuser(), 'started': run.started,
                          'out': os.path.abspath(run.out_root)}, durable=True)
    return p


def injected_runs(path):
    """[(root, start record, reason)] for each directory - ``path`` itself (as given and resolved) and every ancestor - whose
    _records/_injected/ holds an injected run's start record (mark_injected): the products under ``path`` may carry synthetic
    sources. One listing per directory; a local path (core/injected.check_flags checks a remote source over ssh)."""
    out, seen = [], set()
    for start in (os.path.abspath(str(path)), os.path.realpath(str(path))):
        p = start
        while True:
            if p not in seen:
                seen.add(p)
                d = os.path.join(p, '_records', INJECTED_DIR)
                try:
                    names = sorted(n for n in os.listdir(d) if n.endswith('.json'))
                except OSError:
                    names = []
                if names:
                    f = os.path.join(d, names[0])
                    try:
                        with open(f) as fh:
                            why = str(json.load(fh).get('injected') or 'injected')
                    except (OSError, ValueError, AttributeError):
                        why = 'injected (start record unreadable)'
                    out.append((p, f, why))
            parent = os.path.dirname(p)
            if parent == p:
                break
            p = parent
    return out


def atomic_write_json(path, obj, durable=False, place=False):
    """Write ``obj`` as JSON to ``path`` atomically: a temporary file beside it, renamed over ``path`` (on any exception the
    temporary file is removed and the exception propagates). ``durable`` (the unit and run records): the temporary file is
    flushed and fsynced before the rename and the directory fsynced after it (core/fitsio.fsync_fd / fsync_path), so an
    OSError reports a record that is not on disk - a Lustre eviction discards dirty pages, and an error that reaches only the
    page cache is reported by fsync (FINDING-20261122-CUTOUT-WRITER-DISCARDED-PAGES-PASS-AS-DONE). ``place`` (products
    written as JSON, never the unit and run records): written inside core/placement.atomic(path) - its temporary file, placed
    with the existing file's group, mode and ACL, or the directory's rule for a new file; a refusal (PlacementRefusal) renames
    nothing and removes the temporary file. Callers in the modules core/placement covers pass ``place`` explicitly
    (tests/test_placement_coverage.py)."""
    from exopipe.phase3.core.fitsio import fsync_path
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    if place:
        from exopipe.phase3.core import placement     # here: placement imports this module
        with placement.atomic(path) as tmp:
            write_json(tmp, obj, durable=durable)
    else:
        from exopipe.phase3.core.fitsio import fsync_fd
        tmp = f'{path}.tmp.{os.getpid()}'
        try:
            with open(tmp, 'w') as f:
                json.dump(obj, f, indent=1, sort_keys=True, default=str)
                if durable:
                    f.flush()
                    fsync_fd(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    if durable:
        fsync_path(d)


def write_json(path, obj, durable=False):
    """Write ``obj`` as JSON straight into ``path`` (no temporary file of its own), the bytes atomic_write_json writes: for a
    writer that already holds a temporary file, inside core/placement.atomic. ``durable``: flushed and fsynced."""
    from exopipe.phase3.core.fitsio import fsync_fd
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
        if durable:
            f.flush()
            fsync_fd(f.fileno())


def _jsonable_ctx(ctx):
    """A content-test context as stored in a record (JSON types; anything else as its string)."""
    out = {}
    for k, v in ctx.items():
        try:
            json.dumps(v)
            out[k] = v
        except (TypeError, ValueError):
            out[k] = str(v)
    return out


def record_path(out_root, step, unit):
    return os.path.join(out_root, '_records', step, f'{unit}.json')


def load_record(out_root, step, unit):
    p = record_path(out_root, step, unit)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


class Run:
    """One invocation of one step."""

    def __init__(self, step, argv, out_root, cfg, dry_run=False, waivers=None, resume=False, fresh=False,
                 config_sections=None):
        self.step = step
        self.argv = list(argv)
        self.out_root = out_root
        self.cfg = cfg
        self.dry_run = dry_run
        self.resume = resume
        self.fresh = fresh
        self.waivers = list(waivers or [])        # [(test name, ruling text)]
        self.host = socket.gethostname()
        self.pid = os.getpid()
        self.started = utcnow()
        self.run_id = f"{step}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{self.host}_{self.pid}"
        pkg = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self.commit = git_commit(pkg)
        self.units = []
        from exopipe.phase3.core import injected as _inj   # an injected run (EXOPIPE3_INJECTED): every record says why
        self.injected = _inj.reason()
        from exopipe.phase3.core import fallback   # B-30: fallback events of this run that no unit took (outside units)
        self._fallback_mark = fallback.mark()
        # the sections the step declares (CONFIG) plus the shared ones; None = every section (no CONFIG declared)
        self.config_sections = tuple(config_sections) if config_sections is not None else None
        code_fingerprint()          # the code hashes of every module imported so far, as loaded (not as at record time)

    @property
    def config_hash(self):
        """Hash of the config sections this step reads - the config identity --resume compares."""
        return self.cfg.hash(self.config_sections)

    def resume_check(self, unit, inputs, admitted, retest=True):
        """``resume_check`` for a unit of this run, with this step's config hash."""
        return resume_check(self.out_root, self.step, unit, inputs=inputs, admitted=admitted, cfg_hash=self.config_hash,
                            retest=retest)

    def header(self):
        h = {'record_version': RECORD_VERSION, 'step': self.step, 'run_id': self.run_id, 'argv': self.argv,
             'host': self.host, 'pid': self.pid, 'user': getpass.getuser(), 'commit': self.commit,
             'config_hash': self.config_hash, 'config_hash_all': self.cfg.hash(),
             'config_sections': sorted(self.config_sections) if self.config_sections is not None else None,
             'site_sha1': getattr(self.cfg, 'site_sha1', None),
             # [key, repr(old), repr(new), source, authority]; authority: None (unruled key), 'ruling:<ledger ID>',
             # 'non-production out:<dir>' - install and serve refuse products whose ruled override has no ruling
             'config_overrides': [[o[0], repr(o[1]), repr(o[2]), o[3], o[4] if len(o) > 4 else None]
                                  for o in self.cfg.overrides],
             'ruled_overrides': self.cfg.ruled_overrides() if hasattr(self.cfg, 'ruled_overrides') else [],
             'waivers': [{'test': t, 'ruling': r} for t, r in self.waivers], 'dry_run': self.dry_run}
        if getattr(self, 'injected', ''):
            h['injected'] = self.injected         # core/injected.py: why this run carries synthetic sources (record.injected)
        if getattr(self.cfg, 'allow_key', None):  # a per-hour chain step's allowance key (cli._perhour_key; only when set)
            h['allow_key'] = self.cfg.allow_key
        return h

    def _upstream_list(self):
        if not hasattr(self, '_upstream'):
            self._upstream = upstream_refusals()
        return self._upstream

    def upstream_refused(self, name, **meta):
        """The guard every unit loop calls before it opens a unit of one cell: True when an earlier step of the chain item
        refused the cell (record.UPSTREAM_ENV) - the unit is then recorded refused (code UPSTREAM-REFUSED, naming that
        step) WITHOUT being opened, and the loop goes on to its next unit: `if run.upstream_refused(name, **meta): continue`.
        False otherwise (nothing is recorded)."""
        hit = upstream_hit(meta, self._upstream_list())
        if not hit:
            return False
        u = UnitRecord(self, name, meta)
        u.upstream = hit
        u.status, u.reason = 'refused', upstream_reason(hit)
        self.units.append(u)
        u._write_outcome()
        print(f'REFUSED {name}: {u.reason}', flush=True)
        return True

    def waits(self, name, why, **meta):
        """Record the unit ``name`` as waiting (Waiting: ``why``); one of a cell refused upstream is recorded so instead."""
        if not self.upstream_refused(name, **meta):
            with self.unit(name, **meta):
                raise Waiting(why)

    def unit(self, name, **meta):
        u = UnitRecord(self, name, meta)
        gate = getattr(self, 'space_gate', None)       # core/space.Gate (cli.main, writer steps)
        if gate is not None and not self.dry_run:
            try:
                gate.before_unit()
            except Refusal as e:
                # below a space floor (sticky: every later unit too): this unit's refused record is written (over no
                # done record, see below) - its meta, cell and subband included - the run summary and the runner's step
                # outcome name the unit, and the STEP stops
                # (SpaceRefused, a run-level refusal: run_reason is set here, so a step that catches it per unit still ends
                # refused as a whole). The runner then stops the chain item, to be retried when there is room: room is not
                # a property of a cell, so the hour's cells are never recorded refused as gaps (runner.cell_refusals).
                u.status, u.reason = 'refused', f'{e} (the space gate, before this unit: the step stops here)'
                # A record of this unit with status done stays as it is: the unit was not opened, so nothing it describes
                # changed. The run summary and the step outcome (both from self.units) carry the refusal. Who reads such
                # a record later judges it: --resume by its inputs, nights, code, config and content tests; the stages of
                # a 10-minute night pass by their order in time (tier_sublst.out_of_order); install's cleanup by the age
                # of the files it would remove. A record that cannot be read now stays too: it may be a done one.
                self.units.append(u)
                self.run_reason = getattr(self, 'run_reason', None) or f'refused: {e}'
                u.untouched = True
                u._write_outcome()
                raise SpaceRefused(str(e)) from None
        u.upstream = upstream_hit(meta, self._upstream_list())   # opened: refuses the step (UnitRecord.__enter__)
        self.units.append(u)
        return u

    def done_record_stays(self, name):
        """True when the record of unit ``name`` is a done one, or cannot be read now (it may be one)."""
        try:
            return (load_record(self.out_root, self.step, name) or {}).get('status') == 'done'
        except OSError:
            return True                                # a failed read says nothing about the record: not written over
        except (ValueError, AttributeError):
            return False                               # read, and not a record

    def waived(self, test_name):
        """The ruling text if --waive covers this test name, else None."""
        for t, r in self.waivers:
            if t == test_name:
                return r
        return None

    def summary(self):
        by = {}
        for u in self.units:
            by[u.status] = by.get(u.status, 0) + 1
        return by

    def exit_code(self):
        """DESIGN 11.5: 1 if any unit errored; else 2 if any unit was refused (a unit with item refusals that
        completed is done, not refused); else 3 only when EVERY unit had no input; else 0."""
        st = [u.status for u in self.units]
        if 'error' in st:
            return EXIT_ERROR
        if 'refused' in st or self.fallback_outside()[0]:   # B-30 / a refused map: one outside every unit refuses the run
            return EXIT_REFUSED
        if not st:
            return EXIT_NO_INPUT
        if all(s in ('no-input', 'waiting') for s in st):
            return EXIT_NO_INPUT
        if all(s in ('done', 'skipped-valid', 'no-input', 'waiting') for s in st):
            return EXIT_DONE
        return EXIT_ERROR

    def fallback_outside(self):
        """(refusals, counts) of the fallback sites reached during this run that no unit took (core/fallback.py)."""
        from exopipe.phase3.core import fallback
        return fallback.outside(self._fallback_mark)

    def write_summary(self):
        if self.dry_run or getattr(self, 'no_records', False):
            return None
        p = os.path.join(self.out_root, '_records', self.step, '_runs', f'{self.run_id}.json')
        from exopipe.phase3.core.fallback import MAP_KEY
        refs, counts = self.fallback_outside()
        extra = {}
        if counts:
            extra['fallbacks_outside_units'] = dict(sorted(counts.items()))
        if any(k != MAP_KEY for k, _ in refs):
            extra['fallback_refusals_outside_units'] = [{'key': k, 'detail': d} for k, d in refs if k != MAP_KEY]
        if any(k == MAP_KEY for k, _ in refs):
            extra['map_refusals_outside_units'] = [d for k, d in refs if k == MAP_KEY]
        atomic_write_json(p, dict(self.header(), finished=utcnow(), started=self.started, summary=self.summary(),
                                  reason=getattr(self, 'run_reason', None), **extra,
                                  units=[{'unit': u.name, 'status': u.status, 'reason': u.reason,
                                          'n_planned': len(u.planned), 'n_refused_items': len(u.refused_items)}
                                         for u in self.units]), durable=True)
        return p


class UnitRecord:
    """One unit of work. Use as a context manager:

        with run.unit('04h_Full') as u:
            u.add_input(path)
            for p in planned_paths:
                u.plan(p, 'search_frame')          # the outputs this unit owes (from the plan / --dry-run logic)
            ...write...
            u.add_output(out_path, 'master')      # runs the class content tests now
            u.refuse_item(p, 'elevation gate: 18 deg < 25 deg', gate='elevation')   # one planned item refused
    """

    def __init__(self, run, name, meta):
        self.run = run
        self.name = name
        self.meta = dict(meta)
        self.status = 'running'
        self.reason = ''
        self.untouched = False       # refused before it changed anything: an earlier done record stays (_write_outcome)
        self.inputs = {}
        self.admitted = None
        self.outputs = []
        self.tests = []
        self.notes = []
        self.planned = {}            # abs path -> product class: the outputs this unit owes
        self.refused_items = []      # [{'path', 'reason', 'gate'}]: planned items refused by a named gate
        # each night's Phase-1 code version (CUTOVER_READINESS 'Phase-1 provenance'): {'<LST>_<date>': {subband: {run: code}}}
        # of every input that is a Phase-1 file or a Phase-2 product (core/inputs.phase1_code_of)
        self.phase1_code = {}
        self._phase1_seen = {}       # inputs.phase1_source key -> [(night, subband, code)]: one lookup per run subband /
                                     # Science directory and scope
        self.t0 = time.time()
        from exopipe.phase3.core import fallback   # B-30: the fallback sites reached while this unit runs (children
        self._fallback_mark = fallback.mark()       # included: core.legacy.run absorbs theirs into this process)

    # ---- inputs -------------------------------------------------------------------------------------------------
    def add_input(self, path, extra=None):
        fp = fingerprint(path)
        if extra:
            fp.update(extra)
        codes = self._phase1_codes(path)
        if codes:                    # a Phase-1 file or a Phase-2 product: the Phase-1 run(s) and code version behind it
            fp['phase1_code'] = {sb: {'run': c.get('run'), 'pipeline_version': c.get('pipeline_version')}
                                 for _night, sb, c in codes}
            for night, sb, c in codes:
                self.phase1_code.setdefault(night, {}).setdefault(sb, {})[c.get('run') or 'unknown'] = {
                    k: v for k, v in c.items() if k not in ('run', 'subband')}
        self.inputs[os.path.abspath(path)] = fp

    def _phase1_codes(self, path):
        """core/inputs.phase1_code_of(path), looked up once per Phase-1 run subband / Phase-2 Science directory and scope in
        this unit (a staging adds ~700 frames of one run and subband)."""
        from exopipe.phase3.core import inputs
        key = inputs.phase1_source(path)
        if key is None:
            return []
        if key not in self._phase1_seen:
            self._phase1_seen[key] = inputs.phase1_code_of(path)
        return self._phase1_seen[key]

    def set_admitted(self, nights):
        """The admitted night set this unit used (sorted list of 'YYYY-MM-DD'); part of the resume identity, so an
        exclusion change invalidates the unit (deep requirement (d), 2026-10-13)."""
        self.admitted = sorted(nights)

    # ---- outputs and content tests ------------------------------------------------------------------------------
    def add_output(self, path, cls, test=True, **ctx):
        from exopipe.phase3.core import validate
        entry = {'path': os.path.abspath(path), 'class': cls}
        if ctx:
            entry['ctx'] = _jsonable_ctx(ctx)      # the same context is passed back when --resume / verify re-test it
        self.outputs.append(entry)
        if test:
            for r in validate.run(cls, path, **ctx):
                self._record_test(cls, path, r)
        return entry

    def check(self, name, passed, value=None, detail='', cls=None, path=None):
        """Record an inline content test / gate result. A failed check refuses unless --waive covers it."""
        self._record_test(cls, path, {'name': name, 'passed': bool(passed), 'value': value, 'detail': detail})

    def _record_test(self, cls, path, r):
        r = dict(r, cls=cls, path=os.path.abspath(path) if path else None)
        if not r['passed']:
            ruling = self.run.waived(r['name'])
            if ruling:
                r['waived'] = ruling
        self.tests.append(r)

    def failed_tests(self):
        return [t for t in self.tests if not t['passed'] and not t.get('waived')]

    def note(self, text):
        self.notes.append(text)

    def refuse(self, reason, untouched=False):
        """Refuse the WHOLE unit (exit 2). ``untouched``: an earlier done record of it stays (RefusedUntouched)."""
        raise (RefusedUntouched if untouched else Refusal)(reason)

    # ---- planned outputs and item refusals (DESIGN 11.5) --------------------------------------------------------
    def plan(self, path, cls):
        """Declare an output this unit owes. At exit the unit is done only when every planned output was written
        (``add_output``) and passed its content test, or a recorded item refusal names it (``refuse_item``)."""
        p = os.path.abspath(path)
        self.planned[p] = cls
        return p

    def refuse_item(self, path, reason, gate=None):
        """Record that one planned item (an image, a band, a window) is refused by a named gate while the unit goes
        on. A refused item is a complete outcome for that item; the reason is kept in the record."""
        if not reason:
            raise ValueError('refuse_item needs the reason (the gate and its value)')
        self.refused_items.append({'path': os.path.abspath(path), 'reason': str(reason), 'gate': gate})

    # ---- context ------------------------------------------------------------------------------------------------
    def __enter__(self):
        if getattr(self, 'upstream', None):
            # a refused cell's unit opened without the guard (Run.upstream_refused): the step stops before the unit runs
            self.status, self.reason = 'refused', upstream_reason(self.upstream) + (
                ' (its unit was opened without the guard run.upstream_refused: the step stops here)')
            self._write_outcome()
            raise UpstreamRefused(self.reason)
        return self

    def _final_status(self):
        refused = {r['path'] for r in self.refused_items}
        failed = [t for t in self.failed_tests() if t.get('path') not in refused]
        if failed:
            return 'refused', 'content test failed: ' + '; '.join(
                f"{t['name']} ({t.get('detail') or t.get('value')})" for t in failed[:5])
        written = {o['path'] for o in self.outputs}
        if self.planned:
            missing = sorted(p for p in self.planned if p not in written and p not in refused)
            if missing:
                return 'error', (f'{len(missing)} of {len(self.planned)} planned outputs neither written nor refused: '
                                 + ', '.join(missing[:5]) + (' ...' if len(missing) > 5 else ''))
            if not (written & set(self.planned)) and all(p in refused for p in self.planned):
                return 'refused', f'every planned item refused ({len(self.planned)}): ' + '; '.join(
                    f"{os.path.basename(r['path'])}: {r['reason']}" for r in self.refused_items[:5])
            return 'done', (f'{len(refused & set(self.planned))} planned item(s) refused by a gate'
                            if refused & set(self.planned) else '')
        if not self.outputs:
            if self.refused_items:
                return 'refused', f'every item refused ({len(self.refused_items)}): ' + '; '.join(
                    f"{os.path.basename(r['path'])}: {r['reason']}" for r in self.refused_items[:5])
            return 'no-input', self.reason or 'no output written (never a done state)'
        return 'done', ''

    def _loaded_code(self):
        """{absolute path: the hash it was executed with} of every source file this process executed or launched
        (_CODE_RAN) and every file its in-place children loaded (meta.legacy_code)."""
        out = {f: ran_hash(h) for f, h in list(_CODE_RAN.items()) if h}
        for f, h in (self.meta.get('legacy_code') or {}).items():
            out[f] = ran_hash([out[f], str(h)]) if f in out else str(h)
        return out

    def _fallback_state(self):
        """(refusals, counts) of the fallback sites reached since this unit started in its thread, its children's and
        forked workers' included (core/fallback.py); at the unit's end, the events it took."""
        if getattr(self, '_fallback_taken', None) is not None:
            return self._fallback_taken
        from exopipe.phase3.core import fallback
        return fallback.since(self._fallback_mark)

    def __exit__(self, etype, exc, tb):
        from exopipe.phase3.core import fallback
        self._fallback_taken = fallback.take(self._fallback_mark)
        refs = self._fallback_taken[0]
        if refs and (etype is None or (issubclass(etype, Exception) and not issubclass(etype, Refusal))):
            # STICKY (B-30, and a refused memory map of a Lustre file - core/fallback.py MAP_KEY): a fallback site or the
            # map gate refused inside the unit, and code between it and the unit caught it (or the unit went on and failed
            # later) - the unit refuses with the first refusal named. KeyboardInterrupt / SystemExit keep their own
            # outcome (below).
            if etype is not None:
                self.notes.append('after a refusal inside the unit (a fallback site or a memory map of a Lustre file): '
                                  + ''.join(traceback.format_exception(etype, exc, tb))[-4000:])
            key, detail = refs[0]
            self.status, self.reason = 'refused', (f'{fallback.refusal_text(key, detail)} - REFUSED (caught before the '
                                                   f'unit; {len(refs)} refusal(s) in the unit)')
            self._write_outcome()
            return etype is not None
        if etype is None:
            self.status, self.reason = self._final_status()
        elif issubclass(etype, Refusal):
            self.status, self.reason = 'refused', str(exc)
            self.untouched = issubclass(etype, RefusedUntouched)
        elif issubclass(etype, NoInput):
            self.status, self.reason = 'no-input', str(exc)
        elif issubclass(etype, Waiting):
            self.status, self.reason, self.untouched = 'waiting', str(exc), True
        elif issubclass(etype, KeyboardInterrupt):
            self.status, self.reason = 'error', 'interrupted'
        else:
            self.status, self.reason = 'error', ''.join(traceback.format_exception_only(etype, exc)).strip()
            self.notes.append(''.join(traceback.format_exception(etype, exc, tb))[-4000:])
        if self.status in ('done', 'no-input'):         # with outside programs of the reviewed versions only
            from exopipe.phase3.core import outside_code
            loaded = self._loaded_code()
            why = outside_code.refusal(loaded) if outside_code.used(loaded) else None
            if why:
                self.status, self.reason = 'refused', why
        try:
            self._write_outcome()   # an unwritable record: status error, no record left, the exception propagates
        except BaseException:
            if etype is not None and not issubclass(etype, Exception):
                return False        # KeyboardInterrupt / SystemExit keep propagating (the unit is error, no record left)
            raise
        return etype is not None and issubclass(etype, (Refusal, NoInput, Waiting))   # swallow gate outcomes, not errors

    def to_dict(self):
        changed, files = {}, {}
        d = dict(self.run.header(), unit=self.name, meta=self.meta, status=self.status, reason=self.reason,
                 started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(self.t0)), finished=utcnow(),
                 wall_s=round(time.time() - self.t0, 1), inputs=self.inputs, admitted=self.admitted,
                 outputs=self.outputs, tests=self.tests, notes=self.notes, code=code_fingerprint(changed, files),
                 code_files=files, planned=[{'path': p, 'class': c} for p, c in sorted(self.planned.items())],
                 refused_items=self.refused_items, **self._fallback_fields())
        if changed:            # source files edited on disk after this process executed them: the record keeps the run's hash
            d['code_changed_on_disk'] = changed
        if self.phase1_code:   # each night's Phase-1 code version (Orca commit) behind the unit's Phase-1 / Phase-2 inputs
            d['phase1_code'] = self.phase1_code
        return d

    def _fallback_fields(self):
        from exopipe.phase3.core.fallback import MAP_KEY
        refs, counts = self._fallback_state()
        out = {}
        if counts:
            out['fallbacks'] = dict(sorted(counts.items()))
        if any(k != MAP_KEY for k, _ in refs):
            out['fallback_refusals'] = [{'key': k, 'detail': d} for k, d in refs if k != MAP_KEY]
        if any(k == MAP_KEY for k, _ in refs):     # the gate's lines (core/fallback.py): refused maps of Lustre files
            out['map_refusals'] = [d for k, d in refs if k == MAP_KEY]
        return out

    def write(self):
        if self.run.dry_run:
            return
        atomic_write_json(record_path(self.run.out_root, self.run.step, self.name), self.to_dict(), durable=True)

    def _write_outcome(self):
        """Write the record of the unit's outcome (``__exit__``). A unit refused before it changed anything (``untouched``:
        RefusedUntouched, or the space gate) does not write over a done record of an earlier run. When the write fails - any
        exception: an OSError of the disk, an eviction or the quota, a ValueError of a record that cannot be serialized, an
        interrupt - the unit ends 'error' (the run exits 1), NO record of the unit is left at its path (neither this outcome
        nor an earlier run's: a done record there would be adopted by --resume), so a resumed run re-runs the unit, and the
        exception propagates."""
        from exopipe.phase3.core.fitsio import fsync_path
        if self.untouched and self.run.done_record_stays(self.name):
            print(f'[{self.name}] {self.status}; its earlier done record stays '
                  f'({record_path(self.run.out_root, self.run.step, self.name)})', flush=True)
            return
        try:
            self.write()
        except BaseException as e:
            was = f'{self.status}: {self.reason}' if self.reason else str(self.status)
            self.status, self.reason = 'error', (f'RECORD-WRITE: the record of this unit could not be written '
                                                 f'({type(e).__name__}: {e}); its outcome was {was} - no record left, a '
                                                 f'resumed run re-runs the unit')
            p = record_path(self.run.out_root, self.run.step, self.name)
            try:
                os.unlink(p)
                fsync_path(os.path.dirname(p))
            except FileNotFoundError:
                pass
            except OSError as e2:
                self.reason += f'; the record path {p} could not be cleared ({e2})'
            raise


def resume_check(out_root, step, unit, inputs=None, admitted=None, cfg_hash=None, retest=True):
    """(True, reason) when the unit may be skipped under --resume; (False, reason) otherwise.

    Skip only when: a record exists with status done and was written from a clean tree (a commit ending '-dirty' is
    never resumed: its code is not identified by the commit) by a run of the same kind, injected or ordinary
    (core/injected.py: an ordinary run never adopts an injected run's unit, nor the reverse); every recorded input still
    has the same fingerprint (and ``inputs``, when given, equals the recorded input set); the admitted night set is
    unchanged; the code that produced it is unchanged (sha1 of each recorded exopipe module); the config hash is
    unchanged; and every output passes its content test now."""
    rec = load_record(out_root, step, unit)
    if rec is None:
        return False, 'no record'
    if rec.get('status') != 'done':
        return False, f"record status {rec.get('status')}"
    if str(rec.get('commit') or '').endswith('-dirty'):
        return False, f"record written from a dirty tree (commit {rec.get('commit')}): never resumed"
    from exopipe.phase3.core import injected as _inj
    if bool(injected(rec)) != _inj.active():         # never across the injected / ordinary line (core/injected.py)
        return False, (f"record written by an injected run ({injected(rec)}): an ordinary run never adopts its units"
                       if injected(rec) else f"record written by an ordinary run: this run is injected ({_inj.reason()})")
    for p, fp in rec.get('inputs', {}).items():
        if not same_fingerprint(fp, fingerprint(p)):
            return False, f'input changed: {p}'
    if inputs is not None:
        want = {os.path.abspath(p) for p in inputs}
        if want != set(rec.get('inputs', {})):
            return False, 'input set changed'
    if admitted is not None and sorted(admitted) != (rec.get('admitted') or []):
        return False, 'admitted night set changed (exclusions)'
    if cfg_hash is not None and cfg_hash != rec.get('config_hash'):
        return False, 'config changed'
    ok, why = code_current(rec)                         # every recorded module as this process runs it; the children's
    if not ok:
        return False, why
    if retest:
        from exopipe.phase3.core import validate
        for o in rec.get('outputs', []):
            if not os.path.exists(o['path']):
                return False, f"output missing: {o['path']}"
            for r in validate.run(o['class'], o['path'], **(o.get('ctx') or {})):
                if not r['passed']:
                    return False, f"output fails {r['name']}: {o['path']}"
    return True, 'record done; inputs, admitted nights, code, config unchanged; outputs pass their content tests'
