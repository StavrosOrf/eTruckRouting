#!/bin/bash
#SBATCH --job-name=trc_v2_b1
#SBATCH --account=tdsei17344
#SBATCH --partition=cbuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/trc_v2_b1_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

mkdir -p logs/trc_v2 results/trc/mode1_train_v2 results/trc/mode2_train_v2

TASK=${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}
COMMON=(
  --num-envs 16
  --rollout-steps 128
  --rollout-workers 16
  --torch-threads 16
  --device cpu
  --learning-rate 3e-4
  --entropy-coefficient 0.015
  --entropy-end-coefficient 0.002
  --time-multiplier 25
  --selection-objective operating_time
  --validate-every 25
  --checkpoint-every 50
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
  --curriculum EVRoutingEnv/config_files/trc/trc_curriculum_energy_ramp.json
)

if [[ "$TASK" -lt 3 ]]; then
  SEED=$TASK
  RUN="graphppo_full_s${SEED}"
  echo "[$(date -Is)] Launching $RUN on cbuild"
  python scripts/training/train_canonical_ppo.py \
    --run-name "$RUN" \
    --config EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml \
    --total-timesteps 600000 \
    --speed-bonus 1500 \
    --validation-scenarios 40 \
    --output results/trc/mode1_train_v2 \
    --seed "$SEED" \
    "${COMMON[@]}" > "logs/trc_v2/${RUN}.log" 2>&1
elif [[ "$TASK" -lt 6 ]]; then
  SEED=$((TASK - 3))
  RUN="m2_10t3s_graphppo_s${SEED}"
  echo "[$(date -Is)] Launching $RUN on cbuild"
  python scripts/training/train_canonical_ppo.py \
    --run-name "$RUN" \
    --config EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml \
    --total-timesteps 600000 \
    --validation-scenarios 25 \
    --output results/trc/mode2_train_v2 \
    --seed "$SEED" \
    "${COMMON[@]}" > "logs/trc_v2/${RUN}.log" 2>&1
elif [[ "$TASK" -eq 6 ]]; then
  for SEED in 0 1 2; do
    RUN="m2_1t3s_graphppo_s${SEED}"
    echo "[$(date -Is)] Launching $RUN on cbuild"
    python scripts/training/train_canonical_ppo.py \
      --run-name "$RUN" \
      --config EVRoutingEnv/config_files/trc/trc_mode2_1t3s.yaml \
      --total-timesteps 300000 \
      --validation-scenarios 25 \
      --output results/trc/mode2_train_v2 \
      --seed "$SEED" \
      "${COMMON[@]}" > "logs/trc_v2/${RUN}.log" 2>&1
  done
else
  echo "Unexpected SLURM_ARRAY_TASK_ID=$TASK" >&2
  exit 1
fi

echo "[$(date -Is)] Batch 1 task $TASK complete"
