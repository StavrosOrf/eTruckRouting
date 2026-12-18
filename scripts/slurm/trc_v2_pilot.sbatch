#!/bin/bash
#SBATCH --job-name=trc_v2_pilot
#SBATCH --account=tdsei17344
#SBATCH --partition=cbuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/trc_v2_pilot_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /home/sorfanoudakis/EVRP/.venv/bin/activate
export PYTHONPATH=.
export MPLCONFIGDIR="${TMPDIR:-/tmp}/evrp-matplotlib"

mkdir -p logs/trc_v2 results/trc/pilot_v2

TASK=${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}
COMMON=(
  --total-timesteps 300000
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
  --output results/trc/pilot_v2
  --seed 0
)

if [[ "$TASK" -eq 0 ]]; then
  echo "[$(date -Is)] Launching pilot_m1_s0 on cbuild"
  python scripts/training/train_canonical_ppo.py \
    --run-name pilot_m1_s0 \
    --config EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml \
    --validation-scenarios 30 \
    "${COMMON[@]}" > logs/trc_v2/pilot_m1_s0.log 2>&1
elif [[ "$TASK" -eq 1 ]]; then
  echo "[$(date -Is)] Launching pilot_m2_10t3s_s0 on cbuild"
  python scripts/training/train_canonical_ppo.py \
    --run-name pilot_m2_10t3s_s0 \
    --config EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml \
    --validation-scenarios 25 \
    "${COMMON[@]}" > logs/trc_v2/pilot_m2_10t3s_s0.log 2>&1
else
  echo "Unexpected SLURM_ARRAY_TASK_ID=$TASK" >&2
  exit 1
fi

echo "[$(date -Is)] Pilot task $TASK complete"
