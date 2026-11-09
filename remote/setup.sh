#!/usr/bin/env bash
# Run once on a fresh vast.ai instance, from anywhere inside the repo:
#   bash remote/setup.sh
# Installs uv + the locked environment, checks the things that differ between
# rented machines (CUDA driver, EGL rendering for videos, tests), and finally
# offers to log in to your own W&B account.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

echo "== system packages (tmux for detached training, EGL for videos)"
if command -v apt-get >/dev/null; then
  SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq tmux libegl1 libgl1 >/dev/null
fi

echo "== uv"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --group dev

echo "== torch sees the GPU? (uv.lock pins torch built for CUDA 13: driver must support it)"
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available: pick an instance with Max CUDA >= 13.0'; print(torch.__version__, torch.cuda.get_device_name(0))"

echo "== EGL offscreen rendering (needed only for VIDEO=True)"
if MUJOCO_GL=egl uv run python -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\"1\"/></worldbody></mujoco>')
r = mujoco.Renderer(m, 64, 64); r.update_scene(mujoco.MjData(m)); r.render()
" 2>/dev/null; then
  echo "EGL ok -> videos will work"
else
  echo "EGL FAILED -> run training with VIDEO=False"
fi

echo "== contract tests (CPU)"
uv run pytest -q

echo "== W&B (optional: lets train.sh upload metrics, videos, .pt, .onnx)"
source remote/_wandb.sh
if wandb_logged_in; then
  echo "W&B key found -> train.sh logs to W&B"
elif [ -t 0 ]; then
  read -rp "Log training to your own W&B account? [y/N] " ans
  if [[ "$ans" =~ ^[Yy] ]]; then
    bash remote/wandb_login.sh || echo "W&B login skipped -> TensorBoard"
  else
    echo "-> TensorBoard only (log in later with: bash remote/wandb_login.sh)"
  fi
else
  echo "no W&B key -> TensorBoard only (log in later with: bash remote/wandb_login.sh)"
fi
