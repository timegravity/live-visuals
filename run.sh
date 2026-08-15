#!/usr/bin/env bash
# Launch live-visuals: open http://localhost:8765, click Start, speak.
cd "$(dirname "$0")"

# Offline mode skips HuggingFace's startup checks, which can hang for
# minutes when rate-limited — enabled only once the models are cached.
if [ -d "$HOME/.cache/huggingface/hub/models--Tongyi-MAI--Z-Image-Turbo" ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
else
  echo "first run: models will download (tens of GB) — keep the network up"
fi
export PYTHONUNBUFFERED=1

# defaults — override any of these in your shell; see .env.example
export LTX_SIZE=${LTX_SIZE:-2B}
export SCENE_MODEL=${SCENE_MODEL:-zimage}
export SCENE_QUANT=${SCENE_QUANT:-fp8}
export ANIM_QUANT=${ANIM_QUANT:-nf4}
export SCENE_COMPILE=${SCENE_COMPILE:-0}
export PROMPT_LLM=${PROMPT_LLM:-Qwen/Qwen3.5-9B}
export PROMPT_QUANT=${PROMPT_QUANT:-4bit}

# wait for a dying predecessor to release VRAM before loading models
for i in $(seq 1 20); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$used" -lt 5000 ] && break
  sleep 3
done
exec .venv/bin/python web_app.py
