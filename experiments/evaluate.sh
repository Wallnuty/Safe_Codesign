#!/bin/bash
# Evaluate a trained run as in the paper: 1,536 stochastic episodes (three seeds
# x 512) on freshly drawn hazard fields, the evolved body for a co-design run.
# Writes logs/paper/eval/<RUN>.json, which the analysis reads.
#
#   bash experiments/evaluate.sh RUN [RUN ...]
source "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || { echo "usage: evaluate.sh RUN [RUN ...]"; exit 1; }
for run_name in "$@"; do evaluate "$run_name"; done
