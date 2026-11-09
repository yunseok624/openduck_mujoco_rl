# Sourced by setup.sh / train.sh / wandb_login.sh.

# True if this machine has W&B credentials (WANDB_API_KEY, or a key saved by
# remote/wandb_login.sh). Asks wandb itself, offline: no network, no prompt
# (stdin is /dev/null, so wandb cannot ask for a key; older wandb has no
# login(prompt=...) argument, newer one does).
wandb_logged_in() {
  uv run python -c "
import inspect, sys, wandb
kw = {'verify': False}
if 'prompt' in inspect.signature(wandb.login).parameters:
    kw['prompt'] = False
try:
    ok = wandb.login(**kw)
except Exception:
    ok = False
sys.exit(0 if ok else 1)" >/dev/null 2>&1 </dev/null
}

# Where users get their API key, for this wandb version / WANDB_BASE_URL.
wandb_key_url() {
  uv run python -c "import wandb; print(wandb.Settings().app_url.rstrip('/') + '/authorize')" 2>/dev/null
}
