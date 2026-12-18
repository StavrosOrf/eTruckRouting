#!/bin/bash
#SBATCH --job-name=trc_ood_eval
#SBATCH --account=tdsei17344
#SBATCH --partition=cbuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/trc_ood_eval_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

echo "[$(date -Is)] Pre-warming TX and PNW transport graph caches"
python -c "from EVRoutingEnv.utils.utils import load_config; from EVRoutingEnv.models.environment.event_driven_env import EventDrivenTruckEnv; EventDrivenTruckEnv(load_config('EVRoutingEnv/config_files/trc/trc_ood_texas.yaml'), verbose=False, enable_plotting=False).close(); EventDrivenTruckEnv(load_config('EVRoutingEnv/config_files/trc/trc_ood_pnw.yaml'), verbose=False, enable_plotting=False).close()"

echo "[$(date -Is)] Evaluating OOD Texas (200 test seeds)"
python scripts/evaluation/run_canonical_campaign.py \
  --config EVRoutingEnv/config_files/trc/trc_ood_texas.yaml \
  --split test \
  --scenarios 200 \
  --methods EVRoutingEnv/config_files/trc/trc_ood_methods.json \
  --workers 12 \
  --max-policy-steps 1000 \
  --truncate-on-max-steps \
  --output results/trc/ood_texas_test

echo "[$(date -Is)] Evaluating OOD Pacific Northwest (200 test seeds)"
python scripts/evaluation/run_canonical_campaign.py \
  --config EVRoutingEnv/config_files/trc/trc_ood_pnw.yaml \
  --split test \
  --scenarios 200 \
  --methods EVRoutingEnv/config_files/trc/trc_ood_methods.json \
  --workers 12 \
  --max-policy-steps 1000 \
  --truncate-on-max-steps \
  --output results/trc/ood_pnw_test

echo "[$(date -Is)] OOD evaluation complete"
