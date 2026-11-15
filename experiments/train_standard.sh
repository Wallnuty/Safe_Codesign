#!/bin/bash
# The standard ant trained with PPO-Lagrangian: the fixed-body baseline of the
# paper (runs nom_s0, nom_s1, nom_s2). 300M steps, about 20 min on an RTX 3090.
#
#   bash experiments/train_standard.sh SEED
source "$(dirname "$0")/common.sh"
SEED="${1:?usage: train_standard.sh SEED}"
single_body "${RUN_NAME:-nom_s$SEED}" "$SEED"
