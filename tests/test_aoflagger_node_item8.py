"""Node test of peel-port item 8, outside CI: it needs AOFlagger and python-casacore on the node, and an hour of data.  Rerun
it whenever exopipe/phase1/aoflagger_step.AOFLAGGER_VERSION would change.

v2's AOFlagger command (aoflagger_step.command: no -j, -column CORRECTED_DATA) runs on a multi-snapshot MS, and
production's command (today's strategy LWA_opt_GH1.lua, rebuilt from the new file and checked by its sha256; no -column, so
it reads DATA) on a copy, after RFI is injected into one correlation of one baseline at a time: a narrowband burst (2
integrations x 6 channels) in XY only, YX only, XX only and YY only, and a broadband one (1 integration, every channel
without a flag, at least 80% of them) in XX only, each in both DATA and CORRECTED_DATA (a copy of DATA when the source has
none); and two more XY narrowband bursts, one in CORRECTED_DATA only and one in DATA only.  Each burst is on its own
baseline, 30 times the median amplitude of its baseline and correlation.  Asserts, for the binary on PATH:
  1. every sample either strategy flags is flagged in all four correlations (the command line writes one mask);
  2. with the new command, the XY-only and YX-only bursts in both columns and the burst in CORRECTED_DATA only are flagged
     in all four correlations, and no sample of the burst in DATA only is flagged (it reads CORRECTED_DATA);
  3. with today's command, every burst in DATA is flagged (so each one is detectable), and no sample of the burst in
     CORRECTED_DATA only is flagged (without -column it reads DATA).
Reports (PR #199's Risk text), for every burst under each strategy: the injected samples flagged, the other channels of its
integrations flagged, and the samples of that baseline's other integrations flagged, each counted only where the source MS
had no flag, with those integrations.

Data: a copy of an hour MS, by default the 2019-11-22 Stage II block (138 integrations of ~13 s, 109 channels); the
environment's ITEM8_NODE_SOURCE_MS may name a local copy instead.  The copy is cut to the baselines of NANT antennas with the
fewest flags (AOFlagger's strategy runs baseline by baseline, so the cut changes nothing for the baselines kept).  Scratch:
a new folder under ITEM8_NODE_SCRATCH (required; node-local disk, not /tmp), removed at the end unless ITEM8_NODE_KEEP=1.
Run: ITEM8_NODE_SCRATCH=/fast/<user>/x python tests/test_aoflagger_node_item8.py   (exit 0 pass, 1 fail, 2 not run)
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from exopipe.phase1 import aoflagger_step as step      # noqa: E402

DEFAULT_SOURCE = "/lustre/gh/2019-11-22/concat/07_2019-11-22T073509-080450.ms"
TODAY_SHA256 = "7ac4deae028fad2c7ab9af1bcfc0921d02119fd241faae86f723d8e6b61b14b4"
NEW_LINE = "  local flag_polarizations = { 'XY', 'YX' }\n"
TODAY_LINE = "  local flag_polarizations = input:get_polarizations()\n"
NANT = 24
AMP = 30.0
CORR = {"XX": 0, "XY": 1, "YX": 2, "YY": 3}
# (correlation, kind, column): "both" = DATA and CORRECTED_DATA, "corrected" = CORRECTED_DATA only, "data" = DATA only
CASES = [("XY", "narrow", "both"), ("YX", "narrow", "both"), ("XX", "narrow", "both"), ("YY", "narrow", "both"),
         ("XX", "broad", "both"), ("XY", "narrow", "corrected"), ("XY", "narrow", "data")]
READS = {"new": ("both", "corrected"), "today": ("both", "data")}   # the bursts each command can see


def say(msg):
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def sizes(path):
    out = []
    for d, _, fs in os.walk(path):
        out += [(os.path.relpath(os.path.join(d, f), path), os.path.getsize(os.path.join(d, f))) for f in fs]
    return sorted(out)


def copy_checked(src, dst):
    subprocess.run(["cp", "-r", src, dst], check=True)
    if sizes(src) != sizes(dst):
        raise RuntimeError(f"the copy {dst} differs from {src} in its file sizes")


def todays_strategy(path):
    with open(step.STRATEGY_FILE, encoding="utf-8", newline="") as f:
        lines = f.readlines()
    text = "".join(TODAY_LINE if x == NEW_LINE else x for x in lines[3:])
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != TODAY_SHA256:
        raise RuntimeError("today's strategy could not be rebuilt from the new file")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return path


def cut(table, src, dst, nant):
    """dst = src's rows between the nant antennas whose first-integration rows are least flagged"""
    with table(src, ack=False) as t:
        t0 = t.getcell("TIME", 0)
        n0 = int(np.sum(t.getcol("TIME", 0, 200000) == t0))
        a1, a2 = t.getcol("ANTENNA1", 0, n0), t.getcol("ANTENNA2", 0, n0)
        frac = t.getcol("FLAG", 0, n0).mean(axis=(1, 2))
        na = int(max(a1.max(), a2.max())) + 1
        per = np.array([frac[(a1 == a) | (a2 == a)].mean() for a in range(na)])
        ants = sorted(int(a) for a in np.argsort(per, kind="stable")[:nant] if per[a] < 0.5)
        if len(ants) < nant:
            raise RuntimeError(f"only {len(ants)} antennas with under half their samples flagged")
        lst = ",".join(map(str, ants))
        sel = t.query(f"ANTENNA1 IN [{lst}] AND ANTENNA2 IN [{lst}]")
        sel.copy(dst, deep=True)
        sel.close()
    return ants


def add_corrected(table, ms):
    """CORRECTED_DATA = DATA when ms has no CORRECTED_DATA; returns whether it was added"""
    from casacore.tables import makecoldesc
    with table(ms, ack=False, readonly=False) as t:
        if "CORRECTED_DATA" in t.colnames():
            return False
        dm = t.getdminfo("DATA")
        dm["NAME"] = "CORRECTED_DATA_dm"
        t.addcols(makecoldesc("CORRECTED_DATA", t.getcoldesc("DATA")), dm)
        t.putcol("CORRECTED_DATA", t.getcol("DATA"))
    return True


def inject(table, ms, seed=11):
    """the bursts of CASES, each on its own cross baseline with no flag in its burst, in the columns its case names;
    returns their positions"""
    rng = np.random.default_rng(seed)
    with table(ms, ack=False, readonly=False) as t:
        a1, a2, tm = t.getcol("ANTENNA1"), t.getcol("ANTENNA2"), t.getcol("TIME")
        data, flag = t.getcol("DATA"), t.getcol("FLAG")
        corrected = t.getcol("CORRECTED_DATA")
        times = np.unique(tm)
        nt, nchan = len(times), data.shape[1]
        ti = np.searchsorted(times, tm)
        bl = a1.astype(np.int64) * 100000 + a2
        cross = np.unique(bl[a1 != a2])
        # baselines with the fewest flags first
        order = sorted(cross, key=lambda b: (flag[bl == b].mean(), b))
        out, used = [], set()
        for k, (corr, kind, where) in enumerate(CASES):
            t0 = nt // 2 + 12 * k if k < 5 else nt // 2 - 12 * (k - 4)   # the first five as before the column cases
            t_sel = [t0, t0 + 1] if kind == "narrow" else [t0]
            c_sel = list(range(nchan // 2 - 3, nchan // 2 + 3)) if kind == "narrow" else list(range(nchan))
            for b in order:
                if b in used:
                    continue
                rows = [int(np.flatnonzero((bl == b) & (ti == x))[0]) for x in t_sel]
                if kind == "broad":
                    free = ~flag[rows].any(axis=(0, 2))
                    if free.sum() >= 0.8 * nchan:
                        c_sel = [int(x) for x in np.flatnonzero(free)]
                        break
                elif not flag[np.ix_(rows, c_sel)].any():
                    break
            else:
                raise RuntimeError(f"no clean baseline for the {corr} {kind} burst")
            used.add(b)
            c = CORR[corr]
            ok = ~flag[bl == b][..., c]
            med = float(np.median(np.abs(data[bl == b][..., c][ok])))
            ph = np.exp(2j * np.pi * rng.random((len(rows), len(c_sel))))
            for i, r in enumerate(rows):
                if where in ("both", "data"):
                    data[r, c_sel, c] += (AMP * med * ph[i]).astype(data.dtype)
                if where in ("both", "corrected"):
                    corrected[r, c_sel, c] += (AMP * med * ph[i]).astype(corrected.dtype)
            out.append({"corr": corr, "kind": kind, "column": where, "baseline": (int(b // 100000), int(b % 100000)),
                        "rows": rows, "channels": c_sel, "integrations": t_sel, "median_amplitude": med})
        t.putcol("DATA", data)
        t.putcol("CORRECTED_DATA", corrected)
    return out, bl, ti


def main():
    scratch_root = os.environ.get("ITEM8_NODE_SCRATCH")
    if not scratch_root or os.path.abspath(scratch_root).startswith("/tmp"):
        print("NOT RUN: set ITEM8_NODE_SCRATCH to a folder on node-local disk (not /tmp)")
        return 2
    try:
        from casacore.tables import table
    except ImportError:
        print("NOT RUN: python-casacore is not installed")
        return 2
    src = os.environ.get("ITEM8_NODE_SOURCE_MS", DEFAULT_SOURCE)
    version = step.aoflagger_version()
    say(f"AOFlagger on PATH: {version} (pinned {step.AOFLAGGER_VERSION}); source {src}")
    os.makedirs(scratch_root, exist_ok=True)
    w = tempfile.mkdtemp(prefix="aoflagger_node_item8_", dir=scratch_root)
    failures, report = [], {"aoflagger_version": version, "source": src}
    try:
        full = src
        if src.startswith("/lustre/"):
            full = os.path.join(w, "source.ms")
            copy_checked(src, full)
            say("source copied (file sizes checked)")
        sub = os.path.join(w, "cut.ms")
        ants = cut(table, full, sub, NANT)
        if full != src:
            shutil.rmtree(full)
        say(f"cut to {NANT} antennas {ants}")
        report["corrected_data_added"] = add_corrected(table, sub)
        bursts, bl, ti = inject(table, sub)
        with table(sub, ack=False) as t:
            f0 = t.getcol("FLAG")
            report["rows"], report["channels"], report["integrations"] = int(t.nrows()), int(f0.shape[1]), int(ti.max() + 1)
        flags = {}
        for name, lua in (("today", todays_strategy(os.path.join(w, "LWA_opt_GH1.lua"))), ("new", step.STRATEGY_FILE)):
            ms = os.path.join(w, f"{name}.ms")
            shutil.copytree(sub, ms)
            cmd = (step.command(ms) if name == "new" and version == step.AOFLAGGER_VERSION
                   else ["aoflagger", "-strategy", lua, ms])
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd)} failed ({r.returncode}): {(r.stdout + r.stderr)[-400:]}")
            with table(ms, ack=False) as t:
                flags[name] = t.getcol("FLAG")
            say(f"{name}: {' '.join(cmd[:3])} <ms> in {time.time() - t0:.0f} s")
        for name, f in flags.items():
            gained = f & ~f0
            touched = gained.any(axis=2)
            if not f[touched].all():
                failures.append(f"{name}: {int((touched & ~f.all(axis=2)).sum())} samples gained a flag in some"
                                " correlations only")
            report[f"{name}_gained_per_corr"] = {c: int(gained[..., i].sum()) for c, i in CORR.items()}
        for bt in bursts:
            pos = np.ix_(bt["rows"], bt["channels"])
            mine = bl == bl[bt["rows"][0]]
            for name, f in flags.items():
                hit = f[pos].all(axis=-1)
                other = mine.copy()
                other[bt["rows"]] = False
                extra = (f & ~f0)[other].any(axis=2)
                ints = sorted(set(int(x) for x in ti[other][extra.any(axis=1)]))
                rest = np.ones(f.shape[1], bool)
                rest[bt["channels"]] = False
                bt[f"{name}_burst_integrations_other_channels_flagged"] = int((f & ~f0)[bt["rows"]][:, rest].any(axis=-1).sum())
                bt[f"{name}_burst_flagged"] = f"{int(hit.sum())} of {hit.size}"
                bt[f"{name}_other_samples_flagged"] = int(extra.sum())
                bt[f"{name}_other_integrations"] = ints
                seen = bt["column"] in READS[name]
                need = seen and ((name == "new" and bt["corr"] in ("XY", "YX")) or name == "today")
                if need and not hit.all():
                    failures.append(f"{name}: the {bt['corr']} {bt['kind']} burst ({bt['column']}) on {bt['baseline']} is"
                                    f" flagged in all four correlations at {int(hit.sum())} of {hit.size} samples")
                if not seen and f[pos].any():
                    failures.append(f"{name}: the {bt['corr']} burst in {bt['column'].upper()} only on {bt['baseline']},"
                                    f" a column this command does not read, has {int(f[pos].any(axis=-1).sum())} of"
                                    f" {hit.size} samples flagged")
            say(f"{bt['corr']} {bt['kind']} burst ({bt['column']}) on {bt['baseline']} (integrations {bt['integrations']}): today"
                f" {bt['today_burst_flagged']} flagged, {bt['today_burst_integrations_other_channels_flagged']} other"
                f" channels of its integrations, {bt['today_other_samples_flagged']} samples of other integrations; new"
                f" {bt['new_burst_flagged']} flagged, {bt['new_burst_integrations_other_channels_flagged']} other channels"
                f" of its integrations, {bt['new_other_samples_flagged']} samples of other integrations"
                f" {bt['new_other_integrations'][:12]}")
        report["bursts"] = bursts
        for k in ("today_gained_per_corr", "new_gained_per_corr"):
            say(f"{k}: {report[k]}")
        out = os.environ.get("ITEM8_NODE_REPORT")
        if out:
            with open(out, "w") as f:
                json.dump(report, f, indent=1, default=str)
    finally:
        if os.environ.get("ITEM8_NODE_KEEP") != "1":
            shutil.rmtree(w, ignore_errors=True)
    for x in failures:
        say(f"FAIL  {x}")
    say("AOFLAGGER NODE TEST PASS" if not failures else "AOFLAGGER NODE TEST FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
