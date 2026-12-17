#!/bin/bash
#SBATCH --job-name=trc_m1_train
#SBATCH --account=tdsei17344
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/trc_m1_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

mkdir -p logs/trc_m1 results/trc/mode1_train

GROUP=${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}
CFG="EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml"
COMMON=(
  --total-timesteps 2000000
  --num-envs 16
  --rollout-steps 128
  --device cuda:0
  --learning-rate 3e-4
  --entropy-coefficient 0.02
  --time-multiplier 10
  --selection-objective operating_time
  --validation-scenarios 40
  --validate-every 50
  --checkpoint-every 100
  --curriculum EVRoutingEnv/config_files/trc/trc_curriculum_energy_ramp.json
  --output results/trc/mode1_train
)

PIDS=()

launch_run() {
  local run_name="$1"
  shift
  echo "[$(date -Is)] Launching $run_name (group=$GROUP)"
  python scripts/training/train_canonical_ppo.py \
    --run-name "$run_name" \
    "${COMMON[@]}" \
    "$@" > "logs/trc_m1/${run_name}.log" 2>&1 &
  PIDS+=($!)
}

if [[ "$GROUP" -lt 8 ]]; then
  for SEED in 0 1 2; do
    case "$GROUP" in
      0)
        launch_run "graphppo_full_s${SEED}" --config "$CFG" --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --id-free-features --smdp-discount-mode exp_rate --discount-rate 0.01 --rollout-workers 5 --torch-threads 1 --seed "$SEED"
        ;;
      1)
        launch_run "ablate_no_links_s${SEED}" --config "$CFG" --state-encoder hetero_graph --action-head complete_gcn --id-free-features --smdp-discount-mode exp_rate --discount-rate 0.01 --rollout-workers 5 --torch-threads 1 --seed "$SEED"
        ;;
      2)
        launch_run "ablate_indep_head_s${SEED}" --config "$CFG" --state-encoder hetero_graph --action-head independent --action-entity-links --id-free-features --smdp-discount-mode exp_rate --discount-rate 0.01 --rollout-workers 5 --torch-threads 1 --seed "$SEED"
        ;;
      3)
        launch_run "ablate_no_queue_s${SEED}" --config "$CFG" --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --id-free-features --ablate-features queue --smdp-discount-mode exp_rate --discount-rate 0.01 --rollout-workers 5 --torch-threads 1 --seed "$SEED"
        ;;
      4)
        launch_run "ablate_step_disc_s${SEED}" --config "$CFG" --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --id-free-features --smdp-discount-mode step --gamma 0.99 --discount-rate 0.0 --rollout-workers 5 --torch-threads 1 --seed "$SEED"
        ;;
      5)
        launch_run "attention_rl_s${SEED}" --config "$CFG" --state-encoder attention --action-head complete_gcn --id-free-features --smdp-discount-mode exp_rate --discount-rate 0.01 --rollout-workers 5 --torch-threads 1 --seed "$SEED"
        ;;
      6)
        launch_run "maskppo_flat_s${SEED}" --config "$CFG" --state-encoder flat --action-head independent --smdp-discount-mode exp_rate --discount-rate 0.01 --rollout-workers 5 --torch-threads 1 --seed "$SEED"
        ;;
      7)
        launch_run "unmasked_ppo_s${SEED}" --config "$CFG" --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --id-free-features --policy-action-mask structural --invalid-action-mode penalize --smdp-discount-mode exp_rate --discount-rate 0.01 --rollout-workers 5 --torch-threads 1 --seed "$SEED"
        ;;
    esac
  done
elif [[ "$GROUP" -eq 8 ]]; then
  launch_run "sens_soc5_s0" --config EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c_soc5.yaml --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --id-free-features --smdp-discount-mode exp_rate --discount-rate 0.01 --rollout-workers 7 --torch-threads 2 --seed 0
  launch_run "sens_duration_s0" --config EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c_duration.yaml --state-encoder hetero_graph --action-head complete_gcn --action-entity-links --id-free-features --smdp-discount-mode exp_rate --discount-rate 0.01 --rollout-workers 7 --torch-threads 2 --seed 0
else
  echo "Unexpected group index: $GROUP" >&2
  exit 1
fi

rc=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || rc=$?
done
exit "$rc"
