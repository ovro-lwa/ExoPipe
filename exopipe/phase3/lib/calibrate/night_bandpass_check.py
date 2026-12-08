"""The check of one calibration of a night (the driver front end's night bandpass, core/front.night_bandpass): the embedded
Python of gsi-v5.2's deploy/nightly/night_guarded.sh (check(), its lines 25-48;
/opt/devel/pipeline/gsi-v5.2/distributed-pipeline/gpu-subband-imaging/deploy/nightly/night_guarded.sh), with the check
plots' directory an argument (night_guarded.sh writes them under /lustre/pipeline/snapshots_gpu_pipeline/_state).

usage: night_bandpass_check.py <watch state json> <reference table> <check plots dir> <bp_ramp.py>
   GSI_HOME (environment): the gsi deploy whose scripts/run_nightly_lst.py check_table runs (it needs that deploy's
   environment: casacore, yaml, its src/ package)
Prints one line, "OK <table> | <bp_ramp's line>" or "REJECT ...", and exits 0; any other exit is a check that did not run.
The rule: the state's status is successful and it names a bandpass table; the table has 15 bands in increasing frequency, each
under 50% flagged; run_nightly_lst.check_table against the reference passes (median gain ratio, phase scatter and flags per
band); bp_ramp.py's within-band shape check prints OK.
"""
import json
import os
import subprocess
import sys


def main(argv):
    state_path, ref, out_dir, ramp = argv[1:5]
    import numpy as np
    sys.path.insert(0, os.environ["GSI_HOME"] + "/scripts")
    st = json.load(open(state_path))
    if st.get("status") != "successful" or not st.get("bandpass"):
        print("REJECT %s status=%s" % (st.get("role"), st.get("status")))
        return 0
    bp = st["bandpass"]
    from casacore.tables import table
    t = table(bp, ack=False)
    f = t.getcol("FLAG")
    s = t.getcol("SPECTRAL_WINDOW_ID")
    fr = table(t.getkeyword("SPECTRAL_WINDOW"), ack=False).getcol("REF_FREQUENCY") / 1e6
    flags = [float(f[s == k].mean()) for k in range(len(fr))]
    if len(fr) != 15 or not np.all(np.diff(fr) > 0) or max(flags) >= 0.5:
        print("REJECT nspw=%d ordered=%s maxflag=%.2f" % (len(fr), bool(np.all(np.diff(fr) > 0)), max(flags)))
        return 0
    from pathlib import Path
    import run_nightly_lst as rn
    ok, why = rn.check_table(bp, ref, Path(out_dir))
    if not ok:
        print("REJECT " + bp + " | " + why.replace("\n", " ")[:400])
        return 0
    r = subprocess.run([sys.executable, "-W", "ignore", ramp, bp, ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True).stdout.strip()
    print(("OK " + bp + " | " + r) if r.startswith("OK") else ("REJECT " + bp + " | " + r))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
