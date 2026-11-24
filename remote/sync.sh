#!/usr/bin/env bash
# Run on your laptop. Moves code to the instance and logs back, over plain
# ssh + tar (fresh vast.ai images often have no rsync).
#
#   bash remote/sync.sh push <user@host> <port>   # code -> instance (~/openduck_mujoco_rl)
#   bash remote/sync.sh pull <user@host> <port>   # instance logs/ -> ./logs/ (without videos/)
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
    # videos/ is skipped: W&B already has them and they are the bulk of the transfer.
    "${SSH[@]}" "tar czf - --exclude=videos -C $REMOTE_DIR logs" | tar xzf - -C .
    echo "pulled into ./logs (videos/ excluded):"
    ls -1d logs/rsl_rl/*/* 2>/dev/null | tail -5 ;;
  *)
    echo "unknown command: $CMD (push|pull)"; exit 1 ;;
esac
