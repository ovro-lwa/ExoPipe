#!/bin/bash
# exopipe3-drive-keep.sh ENV_FILE - keeps `exopipe3 drive loop` running without an administrator: from the crontab of the user that runs
# ExoPipe v2, on ONE node (deploy/systemd/exopipe3-drive.service does the same as a service of the system, and restarts sooner):
#   */5 * * * * /path/to/deploy/cron/exopipe3-drive-keep.sh /path/to/exopipe3-drive.env
# NOT installed by anything in this repository. ENV_FILE: deploy/systemd/exopipe3-drive.env.example, filled in, with DRIVE_ROOT.
# Copy this script, ENV_FILE and the program of ALERT_CMD to the node's own disk: a call must be able to say that Lustre hangs.
#
# Each call: the driver runs -> nothing to do; it does not (never started, crashed, the node was rebooted) -> it is started, and this
# script stays as its parent. "Runs" is a lock on DRIVE_ROOT/keep.lock, which this script and the driver hold until both have ended,
# on every node (Lustre is mounted with flock). The driver's own LOCK refuses a second driver besides.
# The driver ended: with 0 (SIGTERM: a person or a reboot) - the next call starts it again; with 2 (a refusal that needs a person) -
# DRIVE_ROOT/STOP is written, and no call starts it until that file is removed; with 74 (a refusal that can pass by itself: the recorders'
# folder cannot be read) - an ALARM once an hour, and the next call; with anything else - an ALARM, and the next call.
# To stop it: touch DRIVE_ROOT/STOP, then SIGTERM to the pid that DRIVE_ROOT/LOCK names. Its Slurm jobs go on.
# An ALARM also when the driver runs (this one, or one started by hand) but has ended no pass for 30 min (it hangs, or squeue fails), once
# an hour. Every ALARM line goes to ALERT_CMD as its one argument, when set, and then to DRIVE_ROOT/alarms.log, where the driver writes
# its own.
# When Lustre hangs: each step on it is given up after DRIVE_LUSTRE_S (60 s), with an ALARM once an hour. One call at a time gets that far
# (a lock in /tmp), so the calls do not pile up behind one that cannot be killed.
set -u
while IFS='=' read -r key value || [ -n "$key" ]; do                             # the last line may lack its newline
  case $key in EXOPIPE3_*|DRIVE_*|ALERT_CMD) export "$key=$value";; esac
done < "${1:?usage: exopipe3-drive-keep.sh ENV_FILE}" || exit 1
for key in EXOPIPE3_CODE EXOPIPE3_PYTHON EXOPIPE3_SITE DRIVE_ROOT DRIVE_LOG; do
  [ -n "${!key:-}" ] || { echo "$1 does not set $key" >&2; exit 1; }
done
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONUNBUFFERED=1
umask 0002

lustre() {   # a command that needs Lustre: 124 or 137 when it does not end in time
  timeout -k 5 "${DRIVE_LUSTRE_S:-60}" "$@"
}
alarm() {
  local line="ALARM $1 ($(hostname -s))"
  [ -z "${ALERT_CMD:-}" ] || timeout -k 5 60 $ALERT_CMD "$line"
  lustre bash -c 'echo "$1" >> "$2"' _ "$(date -u +%Y-%m-%dT%H:%M:%SZ) $line" "$DRIVE_ROOT/alarms.log"
}
older() {   # older FILE MINUTES: is the file older, or missing?
  [ -z "$(lustre find "$1" -maxdepth 0 -mmin -"$2" 2> /dev/null)" ]
}
hourly() {   # hourly NAME TEXT: an ALARM, at most once an hour for each NAME
  older "$here.$1" 60 || return 0
  touch "$here.$1"
  alarm "$2"
}

here=${TMPDIR:-/tmp}/exopipe3-drive-keep.$(id -u).$(echo "$DRIVE_ROOT" | cksum | cut -d ' ' -f 1)               # on the node's own disk
exec 8>> "$here"
if ! flock -n 8; then
  ! older "$here" 30 || hourly call "a call of exopipe3-drive-keep.sh has hung for 30 min, and none can look after the driver: does $DRIVE_ROOT answer?"
  exit 0
fi
touch "$here"
if ! lustre bash -c 'mkdir -p "$1" && : >> "$1/keep.lock"' _ "$DRIVE_ROOT"; then
  hourly root "the driver is not looked after: $DRIVE_ROOT cannot be written within ${DRIVE_LUSTRE_S:-60} s"
  exit 1
fi
exec 9>> "$DRIVE_ROOT/keep.lock"
lustre flock -n 9
case $? in
  0) ;;
  1) if older "$DRIVE_ROOT/last_pass.json" 30 && older "$DRIVE_ROOT/keep.lock" 30; then
       hourly pass "the driver runs but has ended no pass for 30 min: $(lustre cat "$DRIVE_ROOT/LOCK" 2> /dev/null), log $DRIVE_LOG"
     fi
     exit 0;;
  *) hourly root "the driver is not looked after: no lock on $DRIVE_ROOT/keep.lock within ${DRIVE_LUSTRE_S:-60} s"
     exit 1;;
esac
lustre test ! -e "$DRIVE_ROOT/STOP" || exit 0
lustre touch "$DRIVE_ROOT/keep.lock"             # the time of this start
{ lustre test -d "$EXOPIPE3_CODE" && cd "$EXOPIPE3_CODE"; } || { hourly code "the driver was not started: no folder $EXOPIPE3_CODE"; exit 1; }
exec 8>&-                                        # the next calls see the driver's lock
setsid -w "$EXOPIPE3_PYTHON" -m exopipe.phase3 drive loop ${DRIVE_ARGS:-} >> "$DRIVE_LOG" 2>&1 < /dev/null
status=$?
last="$(lustre tail -n 1 "$DRIVE_LOG")"
case $status in
  0) ;;
  74) hourly later "the driver cannot start now and is tried again every 5 min: $last";;
  75) holder="$(lustre cat "$DRIVE_ROOT/LOCK")"
      echo "another driver holds $DRIVE_ROOT/LOCK: $holder" >> "$DRIVE_LOG"
      if older "$DRIVE_ROOT/last_pass.json" 30 && older "$DRIVE_ROOT/LOCK" 30; then
        hourly pass "another driver holds $DRIVE_ROOT/LOCK but has ended no pass for 30 min: $holder"
      fi;;
  2) echo "the driver refused to start; see the end of $DRIVE_LOG, then remove this file" > "$DRIVE_ROOT/STOP"
     alarm "the driver refused to start and stays stopped until $DRIVE_ROOT/STOP is removed: $last";;
  *) alarm "the driver ended with status $status and is started again within 5 min: $last";;
esac
exit 0
