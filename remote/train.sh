#!/usr/bin/env bash
# Train on the rented GPU. Run inside tmux so a dropped SSH session does not
# kill training:
#   tmux new -s duck
#   bash remote/train.sh stand            # guide Step 3 (~300 iter)
#   bash remote/train.sh forward          # guide Step 4, forward only (vx in [0, 0.15])
#   bash remote/train.sh omni             # forward/back/sideways/turning, from scratch
#   AUTO_STOP=1 bash remote/train.sh stand forward   # both, then stop the instance
# Detach with Ctrl-b d, re-attach with: tmux attach -t duck
#
# Settings (environment variables):
#   NUM_ENVS=4096  STAND_ITERS=300  FORWARD_ITERS=2000  OMNI_ITERS=4000
#                  (with a resume, *_ITERS is the number of ADDITIONAL iterations)
#   VIDEO=True     (set False if setup.sh reported EGL FAILED)
#   LOGGER         wandb if this machine is logged in to W&B (remote/wandb_login.sh
#                  or WANDB_API_KEY), else tensorboard. Set it to force one.
#   WANDB_PROJECT  W&B project name (default open_duck_rl, see rl_cfg.py)
#   WANDB_USERNAME W&B entity (user or team) to log under; default = the key's own
#
#   Continue a forward run (pick one):
#   RESUME=<run folder>             from logs/rsl_rl/open_duck_velocity/ on this disk
#   RESUME_WANDB=<entity/project/run_id>  from W&B, e.g. on a fresh instance. The
#                  path is on the W&B run page (Overview -> "Run path").
#   RESUME_WANDB_CKPT=model_<N>.pt         with RESUME_WANDB: that checkpoint instead of the latest
#
#   AUTO_STOP=1    when all stages finish (or training fails), wait 60 s and then
#                  STOP this vast.ai instance: GPU billing ends, the disk is kept
#                  (and still billed). Never destroys. Ctrl-C cancels the stop.
#                  Uses the instance's own restricted key (CONTAINER_API_KEY).
# Logs/checkpoints/ONNX go to logs/rsl_rl/<experiment>/<run>/.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || export PATH="$HOME/.local/bin:$PATH"  # uv from setup.sh in a shell opened before it

[ $# -ge 1 ] || { echo "usage: remote/train.sh stand|forward|omni [...]"; exit 1; }
STAGES=("$@")
NUM_ENVS="${NUM_ENVS:-4096}"
VIDEO="${VIDEO:-True}"
AUTO_STOP="${AUTO_STOP:-0}"

##
# Checks that must pass BEFORE hours of training, not after.
##

for s in "${STAGES[@]}"; do
  case "$s" in stand|forward|omni) ;; *) echo "unknown stage: $s (stand|forward|omni)"; exit 1 ;; esac
  # omni always starts from scratch (a resumed forward checkpoint carries the
  # step counter and a collapsed policy std), so RESUME* would be silently ignored.
  if [ "$s" = omni ] && { [ -n "${RESUME:-}" ] || [ -n "${RESUME_WANDB:-}" ]; }; then
    echo "omni trains from scratch: unset RESUME / RESUME_WANDB (they only apply to forward)"; exit 1
  fi
done

if [ -n "${RESUME:-}" ] && [ -n "${RESUME_WANDB:-}" ]; then
  echo "set RESUME or RESUME_WANDB, not both"; exit 1
fi
if [ -n "${RESUME_WANDB_CKPT:-}" ] && [ -z "${RESUME_WANDB:-}" ]; then
  echo "RESUME_WANDB_CKPT needs RESUME_WANDB"; exit 1
fi
if [ -n "${RESUME:-}" ] && [ ! -d "logs/rsl_rl/open_duck_velocity/$RESUME" ]; then
  echo "RESUME: no run folder logs/rsl_rl/open_duck_velocity/$RESUME"; exit 1
fi

source remote/_wandb.sh
if [ -n "${WANDB_API_KEY:-}" ] && ! wandb_logged_in; then
  echo "WANDB_API_KEY is set but wandb rejects it (W&B keys are 40+ characters): fix or unset it"; exit 1
fi
if [ -n "${RESUME_WANDB:-}" ] && ! wandb_logged_in; then
  echo "RESUME_WANDB downloads from W&B: run 'bash remote/wandb_login.sh' first"; exit 1
fi
if [ -z "${LOGGER:-}" ]; then
  if wandb_logged_in; then LOGGER=wandb; else LOGGER=tensorboard; fi
fi
if [ "$LOGGER" = wandb ] && ! wandb_logged_in; then
  echo "LOGGER=wandb but this machine has no W&B key: run 'bash remote/wandb_login.sh' first"; exit 1
fi

VASTAI=(uvx --from vastai vastai)  # vast.ai CLI, run in its own throwaway env
if [ "$AUTO_STOP" = 1 ]; then
  if [ -z "${CONTAINER_ID:-}" ] || [ -z "${CONTAINER_API_KEY:-}" ]; then
    echo "AUTO_STOP=1 needs CONTAINER_ID and CONTAINER_API_KEY, which vast.ai sets inside"
    echo "the instance. Missing here: not on vast.ai, or the shell lost them (check 'env')."
    exit 1
  fi
  "${VASTAI[@]}" --help >/dev/null || { echo "AUTO_STOP: could not install the vastai CLI"; exit 1; }
fi

##
# Auto stop: on normal end or failure, not on Ctrl-C.
##

interrupted=0
trap 'interrupted=1' INT
stop_instance() {
  local rc=$1
  [ "$AUTO_STOP" = 1 ] || return 0
  if [ "$interrupted" = 1 ]; then echo "AUTO_STOP: interrupted by you, instance left running"; return 0; fi
  [ "$rc" -ne 0 ] && echo "training FAILED (exit $rc); stopping anyway so it does not bill idle"
  [ "$LOGGER" = tensorboard ] && echo "note: TensorBoard logs are only on this disk; 'sync.sh pull' after restarting, before destroying"
  echo "AUTO_STOP: stopping instance $CONTAINER_ID in 60 s ($(date '+%F %T')). Ctrl-C to cancel."
  sleep 60 || true
  if [ "$interrupted" = 1 ]; then echo "AUTO_STOP: cancelled"; return 0; fi
  "${VASTAI[@]}" stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
}
trap 'stop_instance $?' EXIT

##
# Train.
##

export MUJOCO_GL=egl
common=(--env.scene.num-envs "$NUM_ENVS" --video "$VIDEO" --agent.logger "$LOGGER")
[ -n "${WANDB_PROJECT:-}" ] && common+=(--agent.wandb-project "$WANDB_PROJECT")
if [ "$LOGGER" = wandb ]; then
  echo "logger: W&B, project ${WANDB_PROJECT:-open_duck_rl}, entity ${WANDB_USERNAME:-<your default>}"
else
  echo "logger: TensorBoard (local only: run 'remote/sync.sh pull' before destroying the instance)"
fi
[ "$AUTO_STOP" = 1 ] && echo "AUTO_STOP: instance $CONTAINER_ID will be stopped after: ${STAGES[*]}"

for STAGE in "${STAGES[@]}"; do
  echo; echo "=== $STAGE ==="
  case "$STAGE" in
    stand)
      uv run train Mjlab-Stand-Flat-OpenDuck "${common[@]}" \
        --agent.max-iterations "${STAND_ITERS:-300}"
      exp=open_duck_stand ;;
    forward)
      extra=()
      if [ -n "${RESUME:-}" ]; then
        extra=(--agent.resume True --agent.load-run "$RESUME")
      elif [ -n "${RESUME_WANDB:-}" ]; then
        extra=(--agent.resume True --wandb-run-path "$RESUME_WANDB")
        [ -n "${RESUME_WANDB_CKPT:-}" ] && extra+=(--wandb-checkpoint-name "$RESUME_WANDB_CKPT")
      fi
      uv run train Mjlab-Velocity-Flat-OpenDuck "${common[@]}" \
        --agent.max-iterations "${FORWARD_ITERS:-2000}" "${extra[@]}"
      exp=open_duck_velocity ;;
    omni)
      uv run train Mjlab-Velocity-Omni-OpenDuck "${common[@]}" \
        --agent.max-iterations "${OMNI_ITERS:-4000}"
      exp=open_duck_omni ;;
  esac
  # Ctrl-C: the trainer may still exit 0, so do not start the next stage.
  [ "$interrupted" = 1 ] && { echo "interrupted"; exit 130; }

  # Newest timestamped run (skips the wandb_checkpoints/ download cache).
  run=$(ls -1 "logs/rsl_rl/$exp" 2>/dev/null | grep -E '^[0-9]{4}-' | sort | tail -1 || true)
  [ -n "$run" ] || { echo "no run folder under logs/rsl_rl/$exp: training did not start"; exit 1; }
  echo "done: logs/rsl_rl/$exp/$run"
  ls "logs/rsl_rl/$exp/$run" | grep -E '\.onnx$|model_[0-9]+\.pt$' | sort -V | tail -3 || true
done
