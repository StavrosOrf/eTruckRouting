#!/bin/bash
#SBATCH --job-name=trc_m1_eval
#SBATCH --account=tdsei17344
#SBATCH --partition=cbuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/trc_m1_eval_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

echo "[$(date -Is)] Pre-warming CA transport graph cache"
python -c "from EVRoutingEnv.utils.utils import load_config; from EVRoutingEnv.models.environment.event_driven_env import EventDrivenTruckEnv; EventDrivenTruckEnv(load_config('EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml'), verbose=False, enable_plotting=False).close()"

echo "[$(date -Is)] Evaluating 24 Mode I learned runs on 500 paired test seeds"
python scripts/evaluation/run_canonical_campaign.py \
  --config EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml \
  --split test \
  --scenarios 500 \
  --methods EVRoutingEnv/config_files/trc/trc_mode1_learned_methods.json \
  --workers 16 \
  --max-policy-steps 1000 \
  --truncate-on-max-steps \
  --output results/trc/mode1_learned_test

echo "[$(date -Is)] Evaluating sens_soc5_s0 on 500 paired test seeds"
python scripts/evaluation/run_canonical_campaign.py \
  --config EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c_soc5.yaml \
  --split test \
  --scenarios 500 \
  --methods EVRoutingEnv/config_files/trc/trc_mode1_sens_soc5_methods.json \
  --workers 1 \
  --max-policy-steps 1000 \
  --truncate-on-max-steps \
  --output results/trc/mode1_sens_soc5_test

echo "[$(date -Is)] Evaluating sens_duration_s0 on 500 paired test seeds"
python scripts/evaluation/run_canonical_campaign.py \
  --config EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c_duration.yaml \
  --split test \
  --scenarios 500 \
  --methods EVRoutingEnv/config_files/trc/trc_mode1_sens_duration_methods.json \
  --workers 1 \
  --max-policy-steps 1000 \
  --truncate-on-max-steps \
  --output results/trc/mode1_sens_duration_test

echo "[$(date -Is)] Mode I evaluation complete"
