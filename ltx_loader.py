"""Load the LTX-Video pipeline, preferring the distilled 2B (8 steps,
~3x faster) and falling back to the base 2B (30 steps).

The distilled single-file checkpoint has no text encoder inside, so the
T5 encoder + tokenizer are loaded from the (already cached) base repo
and passed in explicitly.
"""
import torch

REPO = "Lightricks/LTX-Video"
# Preference order: biggest first. Each is tried only if already cached
# (offline mode), falling through to the next. LTX_SIZE=2B forces the
# small model (needed when sharing VRAM with SDXL).
import os

DISTILLED_FILES = [
    ("13B", "ltxv-13b-0.9.8-distilled.safetensors"),
    ("2B", "ltxv-2b-0.9.6-distilled-04-25.safetensors"),
]
if os.environ.get("LTX_SIZE", "").upper() == "2B":
    DISTILLED_FILES = DISTILLED_FILES[1:]


def load_ltx():
    """Returns (pipe, steps, guidance_scale). Caller moves it to cuda."""
    from diffusers import LTXPipeline
    from huggingface_hub import hf_hub_download
    from transformers import T5EncoderModel, T5TokenizerFast

    for size, fname in DISTILLED_FILES:
        try:
            # Resolve to the local cached file — a URL would be refused in
            # HF offline mode and silently drop us to the slow base model.
            ckpt = hf_hub_download(REPO, fname)
            text_encoder = T5EncoderModel.from_pretrained(
                REPO, subfolder="text_encoder", torch_dtype=torch.bfloat16)
            tokenizer = T5TokenizerFast.from_pretrained(
                REPO, subfolder="tokenizer")
            pipe = LTXPipeline.from_single_file(
                ckpt, text_encoder=text_encoder, tokenizer=tokenizer,
                torch_dtype=torch.bfloat16)
            print(f"[ltx] distilled {size} loaded (8 steps)")
            return pipe, 8, 1.0
        except Exception as e:
            print(f"[ltx] {size} distilled unavailable "
                  f"({type(e).__name__}: {e}); trying next")
    print("[ltx] falling back to base 2B (30 steps)")
    pipe = LTXPipeline.from_pretrained(REPO, torch_dtype=torch.bfloat16)
    return pipe, 30, 3.0


def make_i2v(pipe):
    """Image-to-video pipeline sharing the loaded components (no extra VRAM).
    Used to condition each clip on the previous clip's last frame so
    consecutive clips flow into each other instead of jump-cutting."""
    from diffusers import LTXImageToVideoPipeline
    return LTXImageToVideoPipeline(**pipe.components)
