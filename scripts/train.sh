#!/bin/bash
# Runs a training in the background, so it goes on when the terminal closes.
#
#   scripts/train.sh start BUILD [--name NAME] [trainer options]   start mjm_train on a build from tools/build.py
#   scripts/train.sh stop [NAME]                                   stop a training (all of them without NAME)
#   scripts/train.sh status                                        the runs, and what the running ones print
#
# A run is the folder runs/NAME: the checkpoints, train.jsonl, the trainer's output (train.log) and live/, which
# the app shows. NAME defaults to the task's name and the time. Trainer options go through unchanged, for
# example --iterations 500 --robots 8192 (see build/<task>/mjm_train --help). A stopped training finishes its
# iteration and saves model_latest.bin first. Set RUNS to keep the runs somewhere else.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS="${RUNS:-$ROOT/runs}"

die() { echo "train.sh: $*" >&2; exit 1; }
alive() { [ -f "$1/trainer.pid" ] && kill -0 "$(cat "$1/trainer.pid")" 2>/dev/null; }

running_runs() {
  [ -d "$RUNS" ] || return 0
  for run in "$RUNS"/*/; do
    run="${run%/}"
    if alive "$run"; then echo "$run"; fi
  done
}

start() {
  [ $# -ge 1 ] || die "start needs a build folder, for example: scripts/train.sh start build/walk"
  local build name=""
  build="$(cd "$1" 2>/dev/null && pwd)" || die "no folder $1"
  shift
  [ -x "$build/mjm_train" ] || die "$build has no mjm_train. Build the task first: python tools/build.py <task.json>"
  if [ "${1:-}" = "--name" ]; then
    [ $# -ge 2 ] || die "--name needs a name"
    name="$2"
    shift 2
  fi
  [ -n "$name" ] || name="$(basename "$build")-$(date +%Y%m%d-%H%M%S)"
  [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]] || die "a run name may only have letters, digits, dot, dash and underscore"
  local other
  other="$(running_runs | head -n 1)"
  # two trainings on one GPU each run at about half speed: one at a time
  [ -z "$other" ] || die "$(basename "$other") is training (pid $(cat "$other/trainer.pid")). Stop it first: scripts/train.sh stop $(basename "$other")"
  local run="$RUNS/$name"
  [ ! -e "$run" ] || die "$run exists already. Choose another --name"
  mkdir -p "$run"
  nohup "$build/mjm_train" --data "$build" --out "$run" "$@" > "$run/train.log" 2>&1 &
  echo $! > "$run/trainer.pid"
  sleep 1
  if ! alive "$run"; then
    cat "$run/train.log" >&2
    die "the trainer stopped right away (its output is above)"
  fi
  echo "training $name (pid $(cat "$run/trainer.pid")). Output: $run/train.log"
  echo "Watch it with scripts/app.sh start --open, stop it with scripts/train.sh stop $name"
}

stop() {
  local list
  if [ $# -ge 1 ]; then
    [ -d "$RUNS/$1" ] || die "no run $1"
    list="$RUNS/$1"
  else
    list="$(running_runs)"
  fi
  [ -n "$list" ] || { echo "no training is running"; return 0; }
  while IFS= read -r run; do
    if ! alive "$run"; then echo "$(basename "$run") is not running"; continue; fi
    local pid
    pid="$(cat "$run/trainer.pid")"
    kill -TERM "$pid"
    # the trainer finishes the iteration it is in and saves a checkpoint
    for _ in $(seq 1 600); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    if kill -0 "$pid" 2>/dev/null; then echo "$(basename "$run") is still saving (pid $pid)"; else echo "stopped $(basename "$run")"; fi
    tail -n 1 "$run/train.log"
  done <<< "$list"
}

status() {
  [ -d "$RUNS" ] || { echo "no runs yet ($RUNS)"; return 0; }
  local any=0
  for run in "$RUNS"/*/; do
    run="${run%/}"
    [ -f "$run/train.log" ] || continue
    any=1
    if alive "$run"; then
      echo "$(basename "$run"): training (pid $(cat "$run/trainer.pid"))"
      grep -E '^iteration ' "$run/train.log" | tail -n 1 | sed 's/^/  /' || true
    else
      echo "$(basename "$run"): stopped"
    fi
  done
  [ "$any" = 1 ] || echo "no runs yet ($RUNS)"
}

case "${1:-}" in
  start) shift; start "$@" ;;
  stop) shift; stop "$@" ;;
  status) status ;;
  *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
