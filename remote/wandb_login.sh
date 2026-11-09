#!/usr/bin/env bash
# Log this machine into YOUR W&B account. Run once per machine (the vast.ai
# instance, or your PC if you want `uv run play --wandb-run-path ...`):
#   bash remote/wandb_login.sh
#
# Paste your API key at the prompt (input is hidden). wandb stores it in
# ~/.netrc (mode 600) on this machine only: never in the repo, the logs or a
# command line. Run again to switch account.
#
# No-prompt alternative: set WANDB_API_KEY in the environment instead (e.g. in
# the vast.ai template's environment variables); remote/train.sh picks it up.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || export PATH="$HOME/.local/bin:$PATH"  # uv from setup.sh in a shell opened before it
source remote/_wandb.sh

if [ ! -t 0 ]; then
  echo "needs an interactive terminal; otherwise set WANDB_API_KEY instead"; exit 1
fi
echo "Paste your W&B API key (get it at $(wandb_key_url)):"
read -rs key; echo
[ -n "$key" ] || { echo "empty key, nothing changed"; exit 1; }
# Pass the key through the environment, not argv, so it never shows up in `ps`.
# verify=True checks it against the server before saving.
if WANDB_API_KEY="$key" uv run python -c "
import os, sys, wandb
try:
    ok = wandb.login(key=os.environ['WANDB_API_KEY'], relogin=True, verify=True)
except Exception as e:
    print(f'wandb: {e}'); ok = False
sys.exit(0 if ok else 1)"; then
  echo "saved. remote/train.sh will now log to W&B."
else
  echo "login failed (wrong key or no network); nothing saved"; exit 1
fi
