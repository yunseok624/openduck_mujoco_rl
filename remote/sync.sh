#!/usr/bin/env bash
# Run on your laptop. Moves code to the instance and logs back, over plain
# ssh + tar (fresh vast.ai images often have no rsync).
#
#   bash remote/sync.sh push <user@host> <port>   # code -> instance (~/openduck_mujoco_rl)
#   bash remote/sync.sh pull <user@host> <port>   # newest run in instance logs/ -> ./logs/ (no videos/, last model_*.pt only; ALL=1 for every run)
#
# <user@host> and <port> are from the vast.ai "Connect" button, e.g.
#   ssh -p 41234 root@ssh5.vast.ai  ->  bash remote/sync.sh push root@ssh5.vast.ai 41234
# REMOTE_DIR overrides the folder on the instance (default: openduck_mujoco_rl in $HOME).
set -euo pipefail
cd "$(dirname "$0")/.."

CMD="${1:?usage: remote/sync.sh push|pull <user@host> <port>}"
HOST="${2:?missing <user@host>}"
PORT="${3:?missing <port>}"
[[ "$PORT" =~ ^[0-9]+$ ]] || {
  echo "port must be the number after -p in vast.ai's Connect command, got '$PORT'"
  echo "  ssh -p 40123 root@1.2.3.4 -L 8080:...  ->  bash remote/sync.sh $CMD root@1.2.3.4 40123"
  exit 1
}
REMOTE_DIR="${REMOTE_DIR:-openduck_mujoco_rl}"
SSH=(ssh -p "$PORT" "$HOST")

case "$CMD" in
  push)
    tar czf - --exclude=.venv --exclude=logs --exclude=__pycache__ \
      --exclude=.pytest_cache --exclude=MUJOCO_LOG.TXT . |
      "${SSH[@]}" "mkdir -p $REMOTE_DIR && tar xzf - -C $REMOTE_DIR"
    echo "pushed to $HOST:$REMOTE_DIR" ;;
  pull)
    mkdir -p logs
    # Only the newest run (latest timestamp in the folder name, across all
    # experiments) is pulled; ALL=1 pulls every run. Inside it videos/ is skipped
    # (W&B has them) and of the model_<iter>.pt checkpoints only the highest
    # iteration is sent (ls -v sorts the numbers naturally). The .onnx, params/,
    # git/ and tensorboard events come over as usual.
    if [[ "${ALL:-0}" == 1 ]]; then
      SEL='R=logs'
    else
      SEL='R=$(for d in logs/rsl_rl/*/*; do echo "${d##*/} $d"; done | sort | tail -n 1 | cut -d" " -f2)'
    fi
    LIST='echo "pulling $R" >&2
          find "$R" -type f ! -path "*/videos/*" ! -name "model_*.pt"
          find "$R" -type f -name "model_*.pt" -printf "%h\n" | sort -u |
            while read -r d; do ls -v "$d"/model_*.pt | tail -n 1; done'
    "${SSH[@]}" "cd $REMOTE_DIR && $SEL && { $LIST; } | tar czf - -T -" | tar xzf - -C .
    echo "done (no videos/, last model_*.pt only). Newest runs in ./logs:"
    ls -1dt logs/rsl_rl/*/* 2>/dev/null | head -3 ;;
  *)
    echo "unknown command: $CMD (push|pull)"; exit 1 ;;
esac
