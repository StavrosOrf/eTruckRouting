#!/bin/bash
#SBATCH --job-name=trc_v2_eval_m2
#SBATCH --account=tdsei17344
#SBATCH --partition=cbuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/trc_v2_eval_m2_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

echo "[$(date -Is)] Pre-warming CA transport graph cache"
python -c "from EVRoutingEnv.utils.utils import load_config; from EVRoutingEnv.models.environment.event_driven_env import EventDrivenTruckEnv; EventDrivenTruckEnv(load_config('EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml'), verbose=False, enable_plotting=False).close()"

for SCALE in 1t3s 10t3s 30t3s 50t3s; do
  echo "[$(date -Is)] Evaluating Mode II $SCALE v2 (200 paired test seeds)"
  python scripts/evaluation/run_canonical_campaign.py \
    --config "EVRoutingEnv/config_files/trc/trc_mode2_${SCALE}.yaml" \
    --split test \
    --scenarios 200 \
    --base-seed 0 \
    --methods "EVRoutingEnv/config_files/trc/v2/trc_mode2_${SCALE}_methods.json" \
    --workers 6 \
    --max-policy-steps 2500 \
    --truncate-on-max-steps \
    --output "results/trc/mode2_eval_${SCALE}"
done

echo "[$(date -Is)] Running Mode II 2D zero-shot size grid (50 paired test seeds/cell)"
python scripts/evaluation/eval_trc_size_grid.py \
  --checkpoint results/trc/mode2_train_v2/m2_10t3s_graphppo_s1 \
  --config EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml \
  --scenarios 50 \
  --workers 16 \
  --output results/trc/mode2_size_grid.json

echo "[$(date -Is)] Mode II v2 evaluation complete"
