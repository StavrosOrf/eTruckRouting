#!/bin/bash
#SBATCH --job-name=trc_m2_ft
#SBATCH --account=tdsei17344
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/trc_m2_ft_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

mkdir -p logs/trc_m2 results/trc/mode2_ft

TASK=${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}
if [[ "$TASK" -eq 0 ]]; then
  SCALE="30t3s"
  CFG="EVRoutingEnv/config_files/trc/trc_mode2_30t3s.yaml"
elif [[ "$TASK" -eq 1 ]]; then
  SCALE="50t3s"
  CFG="EVRoutingEnv/config_files/trc/trc_mode2_50t3s.yaml"
else
  echo "Unexpected task id: $TASK" >&2
  exit 1
fi

PIDS=()
for SEED in 0 1 2; do
  RUN_NAME="m2_${SCALE}_ft_s${SEED}"
  INIT_DIR="results/trc/mode2_train/m2_10t3s_graphppo_s${SEED}"
  echo "[$(date -Is)] Launching $RUN_NAME from $INIT_DIR"
  python scripts/training/train_canonical_ppo.py \
    --config "$CFG" \
    --init-from "$INIT_DIR" \
    --state-encoder hetero_graph \
    --action-head complete_gcn \
    --action-entity-links \
    --id-free-features \
    --smdp-discount-mode exp_rate \
    --discount-rate 0.01 \
    --total-timesteps 400000 \
    --num-envs 16 \
    --rollout-steps 128 \
    --rollout-workers 5 \
    --torch-threads 1 \
    --device cuda:0 \
    --learning-rate 1e-4 \
    --entropy-coefficient 0.01 \
    --time-multiplier 10 \
    --selection-objective operating_time \
    --validation-scenarios 25 \
    --validate-every 25 \
    --checkpoint-every 50 \
    --seed "$SEED" \
    --output results/trc/mode2_ft \
    --run-name "$RUN_NAME" \
    > "logs/trc_m2/${RUN_NAME}.log" 2>&1 &
  PIDS+=($!)
done

rc=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || rc=$?
done
exit "$rc"
