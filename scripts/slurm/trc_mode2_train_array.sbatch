#!/bin/bash
#SBATCH --job-name=trc_m2_train
#SBATCH --account=tdsei17344
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=110G
#SBATCH --time=10:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/trc_m2_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

mkdir -p logs/trc_m2 results/trc/mode2_train

GROUP=${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}
COMMON=(
  --rollout-steps 128
  --rollout-workers 5
  --torch-threads 1
  --device cuda:0
  --learning-rate 3e-4
  --entropy-coefficient 0.02
  --time-multiplier 10
  --selection-objective operating_time
  --validation-scenarios 25
  --validate-every 50
  --checkpoint-every 100
  --smdp-discount-mode exp_rate
  --discount-rate 0.01
  --id-free-features
  --curriculum EVRoutingEnv/config_files/trc/trc_curriculum_energy_ramp.json
  --output results/trc/mode2_train
)

PIDS=()

launch_run() {
  local run_name="$1"
  shift
  echo "[$(date -Is)] Launching $run_name (group=$GROUP)"
  python scripts/training/train_canonical_ppo.py \
    --run-name "$run_name" \
    "${COMMON[@]}" \
    "$@" > "logs/trc_m2/${run_name}.log" 2>&1 &
  PIDS+=($!)
}

for SEED in 0 1 2; do
  case "$GROUP" in
    0)
      launch_run "m2_1t3s_graphppo_s${SEED}" --config EVRoutingEnv/config_files/trc/trc_mode2_1t3s.yaml --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --total-timesteps 500000 --num-envs 16 --seed "$SEED"
      ;;
    1)
      launch_run "m2_10t3s_graphppo_s${SEED}" --config EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --total-timesteps 1500000 --num-envs 16 --seed "$SEED"
      ;;
    2)
      launch_run "m2_30t3s_graphppo_s${SEED}" --config EVRoutingEnv/config_files/trc/trc_mode2_30t3s.yaml --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --total-timesteps 1500000 --num-envs 16 --seed "$SEED"
      ;;
    3)
      launch_run "m2_50t3s_graphppo_s${SEED}" --config EVRoutingEnv/config_files/trc/trc_mode2_50t3s.yaml --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --total-timesteps 1500000 --num-envs 16 --seed "$SEED"
      ;;
    4)
      launch_run "m2_75t3s_graphppo_s${SEED}" --config EVRoutingEnv/config_files/trc/trc_mode2_75t3s.yaml --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --total-timesteps 1000000 --num-envs 8 --minibatch-size 128 --seed "$SEED"
      ;;
    5)
      launch_run "m2_10t3s_attention_s${SEED}" --config EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml --state-encoder attention --action-head complete_gcn --total-timesteps 1500000 --num-envs 16 --seed "$SEED"
      ;;
    *)
      echo "Unexpected group index: $GROUP" >&2
      exit 1
      ;;
  esac
done

rc=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || rc=$?
done
exit "$rc"
