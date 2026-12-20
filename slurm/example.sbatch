#!/bin/bash
# Example Slurm job. Replace every <placeholder>, then: sbatch slurm/example.sbatch
# Block 1 flies run groups that need no GPU; block 2 flies LLM groups on one GPU.
#SBATCH --job-name=drone-llm-placement
#SBATCH --partition=<partition>
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=<log folder>/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"                                      # the folder of this release
export OMP_NUM_THREADS=1
PY="<python of the simulation environment>"                 # environment_sim.yml
export LLM_PYTHON="<python of the LLM environment>"         # environment_llm.yml
export LLM_PORT=$(( 8000 + SLURM_JOB_ID % 1000 ))

# 1. groups without a model: the planner controls, the decision-delay sweep, the knee rule
"$PY" scripts/run_llm.py --set control latency knee --seeds 0-29 --without-model --workers "$SLURM_CPUS_PER_TASK"

# 2. groups with a model: one server, one request at a time
bash scripts/start_llm_server.sh g2b -- "$PY" scripts/run_llm.py --set handling --scenario good --variant 'g2b_*' --seeds 0-29
