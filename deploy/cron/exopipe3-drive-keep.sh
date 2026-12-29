#!/bin/bash
# exopipe3-drive-keep.sh ENV_FILE - keeps `exopipe3 drive loop` running without an administrator: from the crontab of the user that runs
# ExoPipe v2, on ONE node (deploy/systemd/exopipe3-drive.service does the same as a service of the system, and restarts sooner):
#   */5 * * * * /path/to/deploy/cron/exopipe3-drive-keep.sh /path/to/exopipe3-drive.env
# NOT installed by anything in this repository. ENV_FILE: deploy/systemd/exopipe3-drive.env.example, filled in, with DRIVE_ROOT.
#
# Each call: the driver runs -> nothing to do; it does not (never started, crashed, the node was rebooted) -> it is started, and this
# script stays as its parent. "Runs" is a lock on DRIVE_ROOT/keep.lock, which this script and the driver hold until both have ended,
# on every node (Lustre is mounted with flock). The driver's own LOCK refuses a second driver besides.
# The driver ended: with 0 (SIGTERM: a person or a reboot) - the next call starts it again; with 2 (a refusal that needs a person) -
# DRIVE_ROOT/STOP is written, and no call starts it until that file is removed; with anything else - an ALARM, and the next call.
# To stop it: touch DRIVE_ROOT/STOP, then SIGTERM to the pid that DRIVE_ROOT/LOCK names. Its Slurm jobs go on.
# An ALARM also when the driver runs but has ended no pass for 30 min (it hangs, or squeue fails), once an hour. Every ALARM line goes to
# DRIVE_ROOT/alarms.log, where the driver writes its own, and to ALERT_CMD as its one argument, when set.
set -u
while IFS='=' read -r key value; do
  case $key in EXOPIPE3_*|DRIVE_*|ALERT_CMD) export "$key=$value";; esac
done < "${1:?usage: exopipe3-drive-keep.sh ENV_FILE}" || exit 1
for key in EXOPIPE3_CODE EXOPIPE3_PYTHON EXOPIPE3_SITE DRIVE_ROOT DRIVE_LOG; do
  [ -n "${!key:-}" ] || { echo "$1 does not set $key" >&2; exit 1; }
done
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONUNBUFFERED=1
umask 0002

alarm() {
  local line="ALARM $1 ($(hostname -s))"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $line" >> "$DRIVE_ROOT/alarms.log"
  [ -z "${ALERT_CMD:-}" ] || timeout 60 $ALERT_CMD "$line"
}
older() {   # older FILE MINUTES: is the file older, or missing?
  [ -z "$(find "$1" -maxdepth 0 -mmin -"$2" 2> /dev/null)" ]
}

mkdir -p "$DRIVE_ROOT" || exit 1
exec 9>> "$DRIVE_ROOT/keep.lock"
if ! flock -n 9; then
  if older "$DRIVE_ROOT/last_pass.json" 30 && older "$DRIVE_ROOT/keep.lock" 30 && older "$DRIVE_ROOT/keep.alarm" 60; then
    touch "$DRIVE_ROOT/keep.alarm"
    alarm "the driver runs but has ended no pass for 30 min: $(cat "$DRIVE_ROOT/LOCK" 2> /dev/null), log $DRIVE_LOG"
  fi
  exit 0
fi
[ ! -e "$DRIVE_ROOT/STOP" ] || exit 0
touch "$DRIVE_ROOT/keep.lock"                    # the time of this start
cd "$EXOPIPE3_CODE" || { alarm "the driver was not started: no folder $EXOPIPE3_CODE"; exit 1; }
setsid -w "$EXOPIPE3_PYTHON" -m exopipe.phase3 drive loop ${DRIVE_ARGS:-} >> "$DRIVE_LOG" 2>&1 < /dev/null
status=$?
case $status in
  0) ;;
  75) echo "another driver holds $DRIVE_ROOT/LOCK: $(cat "$DRIVE_ROOT/LOCK")" >> "$DRIVE_LOG";;
  2) echo "the driver refused to start; see the end of $DRIVE_LOG, then remove this file" > "$DRIVE_ROOT/STOP"
     alarm "the driver refused to start and stays stopped until $DRIVE_ROOT/STOP is removed: $(tail -n 1 "$DRIVE_LOG")";;
  *) alarm "the driver ended with status $status and is started again within 5 min: $(tail -n 1 "$DRIVE_LOG")";;
esac
exit 0
