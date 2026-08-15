"""One-time conversion for the 13B animation model.

bitsandbytes 4-bit quantization cannot load a single-file checkpoint, so
this downloads the LTX-Video 13B distilled weights and saves them as a
diffusers folder at models/ltx13b-transformer. Run once (needs ~30GB disk
and a network connection); afterwards the app picks the 13B up
automatically. Without this folder the app falls back to the 2B model,
which works but animates with less detail.
"""
import torch
from diffusers import LTXVideoTransformer3DModel
from huggingface_hub import hf_hub_download

ckpt = hf_hub_download("Lightricks/LTX-Video",
                       "ltxv-13b-0.9.8-distilled.safetensors")
print("checkpoint downloaded, converting (needs ~30GB RAM)...")
t = LTXVideoTransformer3DModel.from_single_file(ckpt,
                                                torch_dtype=torch.bfloat16)
t.save_pretrained("models/ltx13b-transformer")
print("saved to models/ltx13b-transformer — the app will now use the 13B")
