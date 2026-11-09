# Sourced by setup.sh / train.sh / wandb_login.sh.

# True if this machine has W&B credentials (WANDB_API_KEY, or a key saved by
# remote/wandb_login.sh). Asks wandb itself, offline: no network, no prompt.
wandb_logged_in() {
  uv run python -c "
import sys, wandb
sys.exit(0 if wandb.login(prompt=False, verify=False) else 1)" >/dev/null 2>&1 </dev/null
}

# Where users get their API key, for this wandb version / WANDB_BASE_URL.
wandb_key_url() {
  uv run python -c "import wandb; print(wandb.Settings().app_url.rstrip('/') + '/authorize')" 2>/dev/null
}
