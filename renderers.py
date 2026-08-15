"""Render router outputs to PNG bytes: chart, diagram, or scene image.

Chart/diagram styling follows the dataviz reference palette (dark surface):
series blue #3987e5, surface #1a1a19, white primary ink, muted axis ink.
Static PNGs have no hover layer, so bars carry direct value labels.
"""
import io
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

W, H, DPI = 9.6, 5.44, 100  # 960x544 px

SURFACE = "#1a1a19"
SERIES = "#3987e5"
INK = "#ffffff"
INK_2 = "#c3c2b7"
MUTED = "#898781"
GRID = "#2c2c2a"
BASELINE = "#383835"
BOX_FILL = "#232322"


def _fig():
    fig, ax = plt.subplots(figsize=(W, H), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ax.spines.values():
        s.set_visible(False)
    return fig, ax


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE,
                bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    return buf.getvalue()


def _title(ax, text):
    if text:
        ax.set_title(text, color=INK, fontsize=17, fontweight="semibold",
                     loc="left", pad=16)


def render_chart(spec: dict) -> bytes:
    kind = spec.get("kind", "bar")
    labels = [str(l) for l in spec.get("labels", [])][:12]
    values = [float("nan") if v is None else float(v)
              for v in spec.get("values", [])][:12]
    n = min(len(labels), len(values))
    labels, values = labels[:n], values[:n]
    if n == 0:
        raise ValueError("chart with no data")
    unit = spec.get("unit", "") or ""

    fig, ax = _fig()
    _title(ax, spec.get("title", ""))

    import math
    if kind == "line" and n >= 2:
        ax.plot(range(n), values, color=SERIES, linewidth=2, zorder=3,
                marker="o", markersize=5)
        known = [(i, v) for i, v in enumerate(values) if not math.isnan(v)]
        if known:
            li, lv = known[-1]
            ax.annotate(f"{lv:g}{unit}", (li, lv),
                        textcoords="offset points", xytext=(0, 12),
                        ha="center", color=INK, fontsize=13)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.set_xticks(range(n), labels, color=MUTED, fontsize=12)
        ax.tick_params(axis="y", colors=MUTED, labelsize=11, length=0)
    else:
        bars = ax.bar(range(n), values, width=0.55, color=SERIES, zorder=3)
        for b, v in zip(bars, values):
            ax.annotate(f"{v:g}{unit}",
                        (b.get_x() + b.get_width() / 2, b.get_height()),
                        textcoords="offset points", xytext=(0, 6),
                        ha="center", color=INK, fontsize=13)
        ax.set_xticks(range(n), labels, color=INK_2, fontsize=13)
        ax.set_yticks([])  # bars carry direct labels
        ax.axhline(0, color=BASELINE, linewidth=1.5, zorder=2)
        ax.margins(y=0.15)
    ax.tick_params(colors=MUTED)
    return _png(fig)


def render_diagram(spec: dict) -> bytes:
    nodes = [str(x) for x in spec.get("nodes", [])][:6]
    edges = spec.get("edges", [])
    if not nodes:
        raise ValueError("diagram with no nodes")
    if not edges:  # default: a left-to-right chain
        edges = [[i, i + 1] for i in range(len(nodes) - 1)]

    fig, ax = _fig()
    _title(ax, spec.get("title", ""))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([])
    ax.set_yticks([])

    n = len(nodes)
    gap = 5
    bw = min(24, (88 - gap * (n - 1)) / n)
    bh = 16
    total = n * bw + gap * (n - 1)
    left = (100 - total) / 2 + bw / 2
    xs = [left + i * (bw + gap) for i in range(n)]
    y = 50
    centers = []
    for x, label in zip(xs, nodes):
        box = FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh,
                             boxstyle="round,pad=1.2,rounding_size=2.5",
                             facecolor=BOX_FILL, edgecolor=INK_2,
                             linewidth=1.4, zorder=3)
        ax.add_patch(box)
        short = label if len(label) <= 16 else label[:15] + "…"
        ax.text(x, y, short, ha="center", va="center", color=INK,
                fontsize=13, zorder=4, wrap=True)
        centers.append((x, y))
    for a, b in edges:
        try:
            xa, ya = centers[int(a)]
            xb, yb = centers[int(b)]
        except (IndexError, ValueError):
            continue
        sign = 1 if xb >= xa else -1
        arrow = FancyArrowPatch(
            (xa + sign * (bw / 2 + 1.5), ya), (xb - sign * (bw / 2 + 1.5), yb),
            arrowstyle="-|>", mutation_scale=22, color=INK_2,
            linewidth=1.8, zorder=2)
        ax.add_patch(arrow)
    return _png(fig)


def render_text(spec: dict) -> bytes:
    content = (spec.get("content") or "").strip()
    # normalize LLM LaTeX wrappers; the renderer adds its own $...$
    for tok in ("\\[", "\\]", "$$", "$"):
        content = content.replace(tok, "")
    content = content.strip()
    if not content:
        raise ValueError("text with no content")
    style = spec.get("style", "plain")
    lines = content.split("\n")[:8]

    fig, ax = _fig()
    ax.set_xticks([])
    ax.set_yticks([])

    longest = max(len(l) for l in lines)
    if style == "code":
        size = max(16, min(30, int(660 / max(longest, 1))))
        body = "\n".join(lines)
        ax.text(0.08, 0.5, body, ha="left", va="center", color=INK,
                fontsize=size, family="monospace", linespacing=1.6,
                transform=ax.transAxes)
    else:
        size = max(22, min(46, int(900 / max(longest, 1))))
        text = " ".join(lines)
        if style == "formula":
            try:  # try mathtext; fall back to plain on parse errors
                candidate = text if text.startswith("$") else f"${text}$"
                fig.canvas.draw()  # force font setup before parse test
                from matplotlib.mathtext import MathTextParser
                MathTextParser("agg").parse(candidate, dpi=100, prop=None)
                text = candidate
            except Exception:
                pass
        ax.text(0.5, 0.5, text, ha="center", va="center", color=INK,
                fontsize=size, transform=ax.transAxes, wrap=True)
    return _png(fig)


class SdxlRenderer:
    REPO = "stabilityai/sdxl-turbo"

    @classmethod
    def _snapshot_dir(cls):
        """Path of the cached snapshot, bypassing hub completeness checks
        (we deliberately skip the repo's onnx/flax files)."""
        from pathlib import Path
        from huggingface_hub.constants import HF_HUB_CACHE
        base = Path(HF_HUB_CACHE) / f"models--{cls.REPO.replace('/', '--')}"
        try:
            ref = (base / "refs" / "main").read_text().strip()
            p = base / "snapshots" / ref
            return str(p) if p.exists() else None
        except OSError:
            return None

    def __init__(self):
        import torch
        from diffusers import AutoPipelineForText2Image
        kwargs = dict(torch_dtype=torch.float16, variant="fp16")
        src = self._snapshot_dir()
        if src is None:
            print("[scene] no local snapshot; fetching from hub")
            src = self.REPO
        self.pipe = AutoPipelineForText2Image.from_pretrained(
            src, **kwargs).to("cuda")

    def render(self, prompt: str) -> bytes:
        img = self.render_image(prompt)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    HI_Q_MARKERS = ("photorealistic", "photo-realistic", "realistic",
                    "3d", "hyper-detailed", "cinematic")

    def render_image(self, prompt: str):
        # quality tier: realism/3D requests get more steps + resolution
        hi_q = any(k in prompt.lower() for k in self.HI_Q_MARKERS)
        steps = 4 if hi_q else 2
        w, h = (1024, 576) if hi_q else (768, 512)
        return self.pipe(prompt=prompt, num_inference_steps=steps,
                         guidance_scale=0.0, width=w, height=h).images[0]


class ZImageRenderer:
    """Z-Image-Turbo (6B DiT, 8-NFE distilled) quantized to NF4 so it
    fits beside the 13B animator and the router. Far better anatomy
    than SDXL-Turbo at comparable latency."""
    REPO = "Tongyi-MAI/Z-Image-Turbo"

    @classmethod
    def _snapshot_dir(cls):
        """Cached snapshot path so offline mode never consults the hub."""
        from huggingface_hub.constants import HF_HUB_CACHE
        base = (Path(HF_HUB_CACHE)
                / f"models--{cls.REPO.replace('/', '--')}")
        try:
            ref = (base / "refs" / "main").read_text().strip()
            p = base / "snapshots" / ref
            return str(p) if p.exists() else None
        except OSError:
            return None

    def __init__(self):
        import torch
        from diffusers import (BitsAndBytesConfig as DiffBnb,
                               ZImagePipeline, ZImageTransformer2DModel)
        from transformers import (BitsAndBytesConfig as TfBnb, Qwen3Model)
        src = self._snapshot_dir()
        if src is None:
            print("[scene] no local Z-Image snapshot; fetching from hub")
            src = self.REPO
        # DiT in FP8: Blackwell runs fp8 matmuls natively, so unlike
        # NF4 this is faster than bf16, not just smaller. NF4 fallback
        # if torchao is unavailable. SCENE_QUANT=nf4 forces the old path.
        transformer = None
        if os.environ.get("SCENE_QUANT", "fp8") == "fp8":
            try:
                from diffusers import TorchAoConfig
                from torchao.quantization import (
                    Float8DynamicActivationFloat8WeightConfig, PerRow)
                cfg = Float8DynamicActivationFloat8WeightConfig(
                    granularity=PerRow())
                transformer = ZImageTransformer2DModel.from_pretrained(
                    src, subfolder="transformer",
                    quantization_config=TorchAoConfig(quant_type=cfg),
                    torch_dtype=torch.bfloat16)
                print("[scene] Z-Image DiT in fp8 (torchao)")
            except Exception as e:
                print(f"[scene] fp8 unavailable ({e}); NF4 fallback")
        quant = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                     bnb_4bit_compute_dtype=torch.bfloat16)
        if transformer is None:
            transformer = ZImageTransformer2DModel.from_pretrained(
                src, subfolder="transformer",
                quantization_config=DiffBnb(**quant),
                torch_dtype=torch.bfloat16)
        text_encoder = Qwen3Model.from_pretrained(
            src, subfolder="text_encoder",
            quantization_config=TfBnb(**quant),
            torch_dtype=torch.bfloat16)
        self.pipe = ZImagePipeline.from_pretrained(
            src, transformer=transformer,
            text_encoder=text_encoder, torch_dtype=torch.bfloat16)
        self.pipe.to("cuda")
        print("[scene] Z-Image-Turbo (4-bit) loaded")
        # torch.compile: ~25-30% per step; pre-warm both resolutions at
        # boot so no live render pays the compile cost. SCENE_COMPILE=0
        # disables.
        if os.environ.get("SCENE_COMPILE", "1") == "1":
            try:
                self.pipe.transformer = torch.compile(
                    self.pipe.transformer)
                for _w, _h in ((768, 512), (1024, 576)):
                    self.pipe(prompt="warmup",
                              num_inference_steps=2, guidance_scale=0.0,
                              width=_w, height=_h)
                print("[scene] transformer compiled + warmed")
            except Exception as e:
                print(f"[scene] compile skipped ({e})")

    def render(self, prompt: str) -> bytes:
        img = self.render_image(prompt)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    HI_Q_MARKERS = SdxlRenderer.HI_Q_MARKERS

    def render_image(self, prompt: str):
        hi_q = any(k in prompt.lower() for k in self.HI_Q_MARKERS)
        w, h = (1024, 576) if hi_q else (768, 512)
        # 6 steps (5 DiT forwards): fastest setting that still holds
        # quality against the 9-step distillation target
        return self.pipe(prompt=prompt, num_inference_steps=6,
                         guidance_scale=0.0, width=w, height=h).images[0]


def SceneRenderer():
    """Scene model switch: SCENE_MODEL=sdxl restores the previous
    known-good SDXL-Turbo; default is Z-Image-Turbo."""
    if os.environ.get("SCENE_MODEL", "zimage").lower() == "sdxl":
        return SdxlRenderer()
    return ZImageRenderer()


TRANSFORMER_13B_DIR = str(Path(__file__).parent / "models"
                          / "ltx13b-transformer")


class SceneAnimator:
    """Animates a crisp SDXL still into a ~1s clip via LTX i2v.
    Prefers the 13B distilled transformer quantized to 4-bit (~7GB,
    measured 2.4s/clip, no speed penalty); falls back to the 2B.
    The sharp conditioning image anchors detail either way."""

    def __init__(self):
        import torch
        try:
            from diffusers import (BitsAndBytesConfig,
                                   LTXImageToVideoPipeline,
                                   LTXVideoTransformer3DModel)
            from huggingface_hub import hf_hub_download
            from transformers import T5EncoderModel, T5TokenizerFast
            # FP8 on the 13B: Blackwell-native fp8 matmuls beat NF4's
            # dequant path. ~13GB vs ~7GB — ANIM_QUANT=nf4 if VRAM bites.
            transformer = None
            if os.environ.get("ANIM_QUANT", "fp8") == "fp8":
                try:
                    from diffusers import TorchAoConfig
                    from torchao.quantization import (
                        Float8DynamicActivationFloat8WeightConfig, PerRow)
                    cfg = Float8DynamicActivationFloat8WeightConfig(
                        granularity=PerRow())
                    transformer = (LTXVideoTransformer3DModel
                                   .from_pretrained(
                                       TRANSFORMER_13B_DIR,
                                       quantization_config=TorchAoConfig(
                                           quant_type=cfg),
                                       torch_dtype=torch.bfloat16))
                    print("[animator] 13B transformer in fp8 (torchao)")
                except Exception as e:
                    print(f"[animator] fp8 unavailable ({e}); NF4")
            if transformer is None:
                quant = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16)
                transformer = LTXVideoTransformer3DModel.from_pretrained(
                    TRANSFORMER_13B_DIR, quantization_config=quant,
                    torch_dtype=torch.bfloat16)
            repo = "Lightricks/LTX-Video"
            ckpt = hf_hub_download(repo,
                                   "ltxv-13b-0.9.8-distilled.safetensors")
            text_encoder = T5EncoderModel.from_pretrained(
                repo, subfolder="text_encoder", torch_dtype=torch.bfloat16)
            tokenizer = T5TokenizerFast.from_pretrained(
                repo, subfolder="tokenizer")
            pipe = LTXImageToVideoPipeline.from_single_file(
                ckpt, transformer=transformer, text_encoder=text_encoder,
                tokenizer=tokenizer, torch_dtype=torch.bfloat16)
            pipe.to("cuda")
            self.i2v, self.steps, self.cfg = pipe, 9, 1.0
            print("[animator] 13B distilled (4-bit) loaded")
            return
        except Exception as e:
            print(f"[animator] 13B-4bit unavailable "
                  f"({type(e).__name__}: {e}); using 2B")
        from ltx_loader import load_ltx, make_i2v
        pipe, self.steps, self.cfg = load_ltx()
        pipe.to("cuda")
        self.i2v = make_i2v(pipe)

    class Aborted(Exception):
        """Raised mid-diffusion when a newer sentence preempts the clip."""

    def animate(self, image, prompt: str, abort=None) -> bytes:
        import numpy as np
        # match the still's aspect so the animation swap has no visible
        # reshape (dimensions must be multiples of 32 for LTX)
        ratio = image.width / image.height
        w, h = (896, 512) if ratio > 1.6 else (768, 512)
        image = image.resize((w, h))

        def maybe_abort(pipe, i, t, kwargs):
            if abort is not None and abort():
                raise SceneAnimator.Aborted()
            return kwargs

        frames = self.i2v(
            image=image, prompt=prompt,
            negative_prompt="worst quality, jittery, distorted, "
                            "nudity, nsfw, explicit content, gore",
            width=w, height=h, num_frames=25,
            num_inference_steps=self.steps, guidance_scale=self.cfg,
            callback_on_step_end=maybe_abort,
        ).frames[0]
        rgb = []
        for f in frames:
            arr = np.asarray(f)
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
            rgb.append(arr)
        return encode_mp4(rgb)


UNSPLASH_KEY_FILE = Path(__file__).parent / "unsplash.key"
LOGO_FILE = Path(__file__).parent / "tg-wordmark-print-color-transparent.png"
_logo_png_cache = None


def render_brand_logo() -> bytes:
    """The real TimeGravity wordmark composed on the stage-dark canvas —
    never generated, always correctly spelled."""
    global _logo_png_cache
    if _logo_png_cache is not None:
        return _logo_png_cache
    from PIL import Image
    canvas = Image.new("RGB", (960, 544), SURFACE)
    logo = Image.open(LOGO_FILE).convert("RGBA")
    w = int(960 * 0.78)
    h = int(logo.height * w / logo.width)
    logo = logo.resize((w, h))
    canvas.paste(logo, ((960 - w) // 2, (544 - h) // 2), logo)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    _logo_png_cache = buf.getvalue()
    return _logo_png_cache


def fetch_photo(query: str) -> bytes:
    """Real photograph from Unsplash for subjects generation handles
    poorly (real people, places, photorealism). Raises if no key/result."""
    import json
    import urllib.parse
    import urllib.request
    key = (os.environ.get("UNSPLASH_ACCESS_KEY")
           or UNSPLASH_KEY_FILE.read_text().strip())
    url = ("https://api.unsplash.com/search/photos?per_page=1&query="
           + urllib.parse.quote(query))
    req = urllib.request.Request(url, headers={
        "Authorization": f"Client-ID {key}",
        "Accept-Version": "v1"})
    with urllib.request.urlopen(req, timeout=6) as r:
        results = json.load(r)["results"]
    if not results:
        raise ValueError(f"no photo for {query!r}")
    with urllib.request.urlopen(results[0]["urls"]["regular"],
                                timeout=8) as r:
        return r.read()


def encode_mp4(frames, fps=24) -> bytes:
    import imageio
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        writer = imageio.get_writer(f.name, fps=fps, codec="libx264",
                                    output_params=["-movflags", "+faststart",
                                                   "-pix_fmt", "yuv420p"])
        for fr in frames:
            writer.append_data(fr)
        writer.close()
        return Path(f.name).read_bytes()
