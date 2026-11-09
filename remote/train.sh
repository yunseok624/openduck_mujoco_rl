#!/usr/bin/env bash
# Train on the rented GPU. Run inside tmux so a dropped SSH session does not
# kill training:
#   tmux new -s duck
#   bash remote/train.sh stand      # guide Step 3 (~300 iter)
#   bash remote/train.sh forward    # guide Step 4, forward only (vx in [0, 0.15])
# Detach with Ctrl-b d, re-attach with: tmux attach -t duck
#
# Settings (environment variables):
#   NUM_ENVS=4096  STAND_ITERS=300  FORWARD_ITERS=3000
#   VIDEO=True     (set False if setup.sh reported EGL FAILED)
#   LOGGER         wandb if this machine is logged in to W&B (remote/wandb_login.sh
#                  or WANDB_API_KEY), else tensorboard. Set it to force one.
#   WANDB_PROJECT  W&B project name (default open_duck_rl, see rl_cfg.py)
#   WANDB_USERNAME W&B entity (user or team) to log under; default = the key's own
#   RESUME=<run folder>  continue that forward run instead of starting fresh
# Logs/checkpoints/ONNX go to logs/rsl_rl/<experiment>/<run>/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"  # uv from setup.sh, even in a shell opened before it

STAGE="${1:?usage: remote/train.sh stand|forward}"
NUM_ENVS="${NUM_ENVS:-4096}"
VIDEO="${VIDEO:-True}"
source remote/_wandb.sh
if [ -n "${WANDB_API_KEY:-}" ] && ! wandb_logged_in; then
  echo "WANDB_API_KEY is set but wandb rejects it (W&B keys are 40+ characters): fix or unset it"; exit 1
fi
if [ -z "${LOGGER:-}" ]; then
  if wandb_logged_in; then LOGGER=wandb; else LOGGER=tensorboard; fi
fi
if [ "$LOGGER" = wandb ] && ! wandb_logged_in; then
  echo "LOGGER=wandb but this machine has no W&B key: run 'bash remote/wandb_login.sh' first"; exit 1
fi
export MUJOCO_GL=egl

common=(--env.scene.num-envs "$NUM_ENVS" --video "$VIDEO" --agent.logger "$LOGGER")
[ -n "${WANDB_PROJECT:-}" ] && common+=(--agent.wandb-project "$WANDB_PROJECT")
if [ "$LOGGER" = wandb ]; then
  echo "logger: W&B, project ${WANDB_PROJECT:-open_duck_rl}, entity ${WANDB_USERNAME:-<your default>}"
else
  echo "logger: TensorBoard (local only: run 'remote/sync.sh pull' before destroying the instance)"
fi

case "$STAGE" in
  stand)
    uv run train Mjlab-Stand-Flat-OpenDuck "${common[@]}" \
      --agent.max-iterations "${STAND_ITERS:-300}"
    exp=open_duck_stand ;;
  forward)
    extra=()
    [ -n "${RESUME:-}" ] && extra=(--agent.resume True --agent.load-run "$RESUME")
    uv run train Mjlab-Velocity-Flat-OpenDuck "${common[@]}" \
      --agent.max-iterations "${FORWARD_ITERS:-3000}" "${extra[@]}"
    exp=open_duck_velocity ;;
  *)
    echo "unknown stage: $STAGE (stand|forward)"; exit 1 ;;
esac

run=$(ls -1 "logs/rsl_rl/$exp" 2>/dev/null | sort | tail -1)
[ -n "$run" ] || { echo "no run folder under logs/rsl_rl/$exp: training did not start"; exit 1; }
echo
echo "done: logs/rsl_rl/$exp/$run"
ls "logs/rsl_rl/$exp/$run" | grep -E '\.onnx$|model_[0-9]+\.pt$' | sort -V | tail -3 || true
