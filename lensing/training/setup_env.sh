#!/usr/bin/env bash
# Environment for every training job: source it before running a script from training/.
#     source setup_env.sh
# Venv: $LENSING_VENV (default ./.venv). Caches: $CACHE_DIR (default ~/.cache).

# Module set the venv's wheels were built against (Alliance clusters, StdEnv/2023).
module load StdEnv/2023 python/3.11.5 cuda/12.6

# A stray ~/.local package would otherwise shadow the venv.
export PYTHONNOUSERSITE=1

_VENV="${LENSING_VENV:-.venv}"
if [ ! -d "$_VENV" ]; then
  echo "setup_env.sh: venv not found at $_VENV; create it or set LENSING_VENV." >&2
  return 1 2>/dev/null || exit 1
fi
source "$_VENV/bin/activate"

_CACHE="${CACHE_DIR:-$HOME/.cache}"
export XDG_CACHE_HOME="$_CACHE"
export HF_HOME="$_CACHE/huggingface"
export TORCH_HOME="$_CACHE/torch"
export PIP_CACHE_DIR="$_CACHE/pip"

# Match BLAS/OpenMP threads to the SLURM CPU allocation (default 1).
: "${OMP_NUM_THREADS:=${SLURM_CPUS_PER_TASK:-1}}"
export OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
