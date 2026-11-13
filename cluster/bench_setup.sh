#!/bin/bash
# One-time setup for cluster/bench_pointgoal2.sbatch: the conda environment for
# mjx-safety-gym. Run it on the LOGIN node, which has internet; the compute
# nodes then use the env from the shared home. Safety-Gymnasium runs on the
# laptop instead (scripts/bench/run_sg_laptop.sh): it needs no GPU, and the
# laptop's CPU is the fairer, modern one.
#
#   bash cluster/bench_setup.sh
#
#   mjxsg  mjx-safety-gym 0.1.6 (the MJX-JAX package this repo forked), with
#          its own jax 0.6.0 + CUDA 12 wheels (~3 GB). Its package is also
#          called mjx_safety_gym, so it can never share an env with this repo.
set -eu
source ~/miniconda3/etc/profile.d/conda.sh
if ! conda env list | grep -qE '^mjxsg\s'; then
  conda create -y -q -n mjxsg python=3.11
  conda run -n mjxsg pip install -q --no-cache-dir "mjx-safety-gym==0.1.6" "jax[cuda12]==0.6.0"
fi
# Imports only: the login node has no GPU, so jax lists CPU here; the sbatch
# checks for the GPU on the compute node.
(cd /tmp && conda run -n mjxsg python -I -c "import mjx_safety_gym, jax; print('mjx-safety-gym', mjx_safety_gym.__version__, 'jax', jax.__version__)")
echo "setup done; now: sbatch cluster/bench_pointgoal2.sbatch"
