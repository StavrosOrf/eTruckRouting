#!/bin/bash
#SBATCH --job-name=trc_v2_b2
#SBATCH --account=tdsei17344
#SBATCH --partition=cbuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/trc_v2_b2_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

mkdir -p logs/trc_v2 results/trc/mode2_ft_v2

TASK=${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}
COMMON=(
  --num-envs 16
  --rollout-steps 128
  --rollout-workers 16
  --torch-threads 16
  --device cpu
  --total-timesteps 250000
  --learning-rate 1e-4
  --entropy-coefficient 0.008
  --entropy-end-coefficient 0.001
  --time-multiplier 25
  --selection-objective operating_time
  --validation-scenarios 25
  --validate-every 20
  --checkpoint-every 40
  --state-encoder hetero_graph
  --action-head complete_gcn
  --action-entity-links
  --id-free-features
  --scale-invariant-gnn
  --attention-action-pool
  --goal-aware-action-features
  --safety-mask
  --smdp-discount-mode exp_rate
  --discount-rate 0.01
  --output results/trc/mode2_ft_v2
)

if [[ "$TASK" -lt 3 ]]; then
  SEED=$TASK
  RUN="m2_30t3s_ft_s${SEED}"
  INIT="results/trc/mode2_train_v2/m2_10t3s_graphppo_s${SEED}"
  echo "[$(date -Is)] Launching $RUN from $INIT"
  python scripts/training/train_canonical_ppo.py \
    --run-name "$RUN" \
    --config EVRoutingEnv/config_files/trc/trc_mode2_30t3s.yaml \
    --init-from "$INIT" \
    --minibatch-size 256 \
    --seed "$SEED" \
    "${COMMON[@]}" > "logs/trc_v2/${RUN}.log" 2>&1
elif [[ "$TASK" -lt 6 ]]; then
  SEED=$((TASK - 3))
  RUN="m2_50t3s_ft_s${SEED}"
  INIT="results/trc/mode2_train_v2/m2_10t3s_graphppo_s${SEED}"
  echo "[$(date -Is)] Launching $RUN from $INIT"
  python scripts/training/train_canonical_ppo.py \
    --run-name "$RUN" \
    --config EVRoutingEnv/config_files/trc/trc_mode2_50t3s.yaml \
    --init-from "$INIT" \
    --minibatch-size 128 \
    --seed "$SEED" \
    "${COMMON[@]}" > "logs/trc_v2/${RUN}.log" 2>&1
else
  echo "Unexpected SLURM_ARRAY_TASK_ID=$TASK" >&2
  exit 1
fi

echo "[$(date -Is)] Batch 2 task $TASK complete"
