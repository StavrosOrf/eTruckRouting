#!/bin/bash
#SBATCH --job-name=trc_v2_eval_m1
#SBATCH --account=tdsei17344
#SBATCH --partition=cbuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/trc_v2_eval_m1_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

echo "[$(date -Is)] Pre-warming CA transport graph cache"
python -c "from EVRoutingEnv.utils.utils import load_config; from EVRoutingEnv.models.environment.event_driven_env import EventDrivenTruckEnv; EventDrivenTruckEnv(load_config('EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml'), verbose=False, enable_plotting=False).close()"

echo "[$(date -Is)] Evaluating Mode I GraphPPO v2 (500 paired test seeds)"
python scripts/evaluation/run_canonical_campaign.py \
  --config EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml \
  --split test \
  --scenarios 500 \
  --base-seed 0 \
  --methods EVRoutingEnv/config_files/trc/v2/trc_mode1_learned_methods.json \
  --workers 3 \
  --max-policy-steps 1000 \
  --truncate-on-max-steps \
  --output results/trc/mode1_learned_test

echo "[$(date -Is)] Mode I v2 evaluation complete"
