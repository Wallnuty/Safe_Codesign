# Shared by the experiment launchers: the paper's settings, where runs go, and
# how a command is run. Sourced, not run.
#
# Every flag below is the setting behind the paper's results (Table 1 and
# Section 5): the random hazard field at budget 2, PPO-Lagrangian with one
# multiplier per design family, MuJoCo Warp. Environment overrides:
#   PY          the Python to use (default: python)
#   CKPT_ROOT   where runs are written (default: checkpoints, one dir per run)
#   LOG_ROOT    where logs and evaluations go (default: logs/paper); the analysis
#               reads <LOG_ROOT>/queue/<run>.log and <LOG_ROOT>/eval/<run>.json
#   DRY_RUN=1   print each command instead of running it
#   STEPS, NUM_EVALS, NUM_ENVS, ...   shorter or smaller runs (see each launcher);
#               the defaults are the paper's
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-python}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints}"
LOG_ROOT="${LOG_ROOT:-logs/paper}"
# MuJoCo Warp allocates its own GPU buffers outside JAX's memory pool.
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}"

# The task: an 11 m corridor with 20 hazard discs (r = 0.16 m) placed at random on
# every reset. Linear penetration cost for grounded parts within 2 cm, cost 50 for
# a flip or a corridor exit (both end the episode), a finish line ending a success.
TASK_FLAGS=(--robot ant --task minefield --hazard_size 0.16 --hazard_placement random
  --hazard_lidar --no-foot_obstacle_obs --foot_hazard_grid 7 --foot_hazard_rings 0 --finish_line
  --hazard_cost_shape linear --ground_contact_eps 0.02 --flip_cost 50
  --no-corridor_walls --terminate_out_of_bounds --exit_cost 50 --boundary_cost_weight 0
  --matmul_precision highest --impl warp)
# PPO-Lagrangian at budget 2 per episode (the budget bounds the episode total).
SAFE_FLAGS=(--safety_budget 2 --adaptive_budget_horizon --lagrangian_multiplier_lr 6e-5
  --lagrangian_multiplier_max 3.0 --initial_lagrange_multiplier 0.01)
# Large-batch PPO, 256 x 4 policy (Table 1).
PPO_FLAGS=(--num_envs "${NUM_ENVS:-4096}" --num_minibatches 32 --batch_size 128 --learning_rate 2e-4
  --policy_hidden_layer_sizes 256 256 256 256)

# run NAME CMD...: print the command, then run it with its output saved to
# <LOG_ROOT>/queue/NAME.log (the training log the analysis reads).
run() {
  local name="$1"; shift
  echo "+ $*"
  [ "${DRY_RUN:-0}" = 1 ] && return 0
  mkdir -p "$LOG_ROOT/queue"
  "$@" 2>&1 | tee "$LOG_ROOT/queue/$name.log"
}

# single_body NAME SEED [flags...]: one body, 300M steps (the standard ant, or an
# evolved body retrained from scratch with --body_from).
single_body() {
  local name="$1" seed="$2"; shift 2
  run "$name" "$PY" -u -m mjx_safety_gym.algorithms.train_ppo "${TASK_FLAGS[@]}" \
    --penalizer ppo_lagrangian "${SAFE_FLAGS[@]}" "${PPO_FLAGS[@]}" \
    --num_timesteps "${STEPS:-300000000}" --num_evals "${NUM_EVALS:-11}" \
    --seed "$seed" --checkpoint_logdir "$CKPT_ROOT/$name" "$@"
}

# codesign NAME SEED RANKING PENALIZER: 2B steps of co-design. 64 designs from an
# 8-component mixture; design updates from 200M steps, pruning every 200M, the
# design frozen for the final 300M; one Lagrange multiplier per component.
codesign() {
  local name="$1" seed="$2" ranking="$3" penalizer="$4"
  local steps="${STEPS:-2000000000}"
  run "$name" "$PY" -u -m mjx_safety_gym.algorithms.train_ppo "${TASK_FLAGS[@]}" \
    --penalizer "$penalizer" "${SAFE_FLAGS[@]}" --lagrange_per_component \
    --design_optimization --design_objective speed --design_cost_weight 0 --design_ranking "$ranking" \
    --num_morphologies "${NUM_MORPHOLOGIES:-64}" --design_components 8 --design_updates_per_eval 3 \
    --design_lr 0.08 --chop_freq "${CHOP_FREQ:-200000000}" \
    --steps_before_design_update "${STEPS_BEFORE:-200000000}" \
    --steps_after_design_update "${STEPS_AFTER:-300000000}" \
    "${PPO_FLAGS[@]}" --num_eval_envs "${NUM_EVAL_ENVS:-64}" --num_eval_episodes 5 \
    --num_timesteps "$steps" --design_tmax "$steps" --num_evals "${NUM_EVALS:-41}" \
    --seed "$seed" --checkpoint_logdir "$CKPT_ROOT/$name"
}

# evaluate RUN: 1,536 stochastic episodes (three seeds x 512) on fresh layouts,
# the evolved body for a co-design run; writes <LOG_ROOT>/eval/RUN.json.
evaluate() {
  local name="$1"
  echo "+ $PY scripts/eval_design.py --run $CKPT_ROOT/$name ..."
  [ "${DRY_RUN:-0}" = 1 ] && return 0
  mkdir -p "$LOG_ROOT/eval"
  "$PY" scripts/eval_design.py --run "$CKPT_ROOT/$name" --budget 2 --hazard_placement random \
    --seeds 0 1 2 --json "$LOG_ROOT/eval/$name.json"
}
