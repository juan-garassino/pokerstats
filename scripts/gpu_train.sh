#!/usr/bin/env bash
# Train on a fresh Linux GPU machine (rented box or a Colab terminal).
#
#   git clone -b engine-rewrite https://github.com/juan-garassino/pokerstats.git && cd pokerstats
#   bash scripts/gpu_train.sh 600                     # minutes; all table sizes, from scratch
#   bash scripts/gpu_train.sh 600 checkpoints/x.pt    # continue from a checkpoint you copied over
#
# Checkpoints are not in git: copy one over (scp, Drive) to continue a run, and copy
# checkpoints/all_sizes_gpu.pt back when it is done.
set -euo pipefail
MINUTES="${1:-600}"
RESUME="${2:-}"

command -v cargo >/dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y; source "$HOME/.cargo/env"; }
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv sync
uv run pytest tests/test_learn.py -q

ARGS=(--players 2 3 4 5 6 7 8 9 --minutes "$MINUTES" --tables 16384 --width 512 --blocks 3
      --eval-every 500 --device cuda --out checkpoints/all_sizes_gpu.pt)
if [ -n "$RESUME" ]; then
  # A resumed run keeps the checkpoint's network size and starts with a low exploration bonus.
  ARGS+=(--resume "$RESUME" --entropy 0.004 --entropy-final 0.002)
fi
PYTHONUNBUFFERED=1 uv run python -m pokerStats.learn.train "${ARGS[@]}" 2>&1 | tee train_gpu.log
