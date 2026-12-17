#!/bin/bash
#SBATCH --job-name=trc_m1_base
#SBATCH --account=tdsei17344
#SBATCH --partition=cbuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/trc_m1_base_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

echo "[$(date -Is)] Starting Mode I 500-seed test baseline campaign"
python scripts/evaluation/run_canonical_campaign.py \
  --config EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml \
  --split test \
  --scenarios 500 \
  --methods EVRoutingEnv/config_files/trc/trc_mode1_baselines.json \
  --workers 4 \
  --output results/trc/mode1_baselines_test
