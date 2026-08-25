# live-visuals

Speak, and watch your words become visuals in real time. live-visuals is a
fully local speech-to-visuals engine: you talk into your browser's
microphone, and every sentence renders as the right kind of visual within a
few seconds — a truthful chart when you dictate numbers, a diagram when you
describe a process, a large formula card when you say an equation, or a
generated (and animated) scene when you tell a story. Built by
[timegravity](https://timegravity.ai) for live teaching, explaining to
stakeholders, and visual storytelling. Everything runs on your own GPU;
nothing leaves your machine.

![sample generated scene](docs/sample-output.png)

*A scene still generated live from one spoken sentence.*

## What it does

- **Live routing** — each sentence is classified (chart / diagram / text /
  scene / photo / skip) by a local LLM and rendered by the matching engine.
- **Truthful charts** — chart values render *only* if you literally spoke
  them; the router can never invent data. Dictated figures accumulate
  across sentences into one growing dataset, correct themselves when you
  restate a value, and reset when you switch metrics.
- **Story mode** — narration renders as illustrated scenes with a still in
  ~2-3s, upgraded to a short animated clip moments later. A genre latch
  keeps slides out of stories and stories out of business talk.
- **Speech understanding** — multilingual transcription (non-English is
  translated on the fly), mishearing correction from context, voice
  commands ("clear the chart", "reset the context", "zoom in").
- **Session recording** — one click downloads your whole session as an MP4
  with your voice, the visuals, and subtitles.

## Quickstart

Requirements: Linux (WSL2 works), Python 3.12, an NVIDIA GPU
(48GB VRAM for the full stack — see the table below for smaller setups),
~100GB free disk for models, and a Chromium-based browser for the mic.

```bash
git clone https://github.com/timegravity/live-visuals.git live-visuals
cd live-visuals
python3 -m venv .venv
.venv/bin/pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
./run.sh          # first run downloads models — expect a long wait
```

Open **http://localhost:8765**, click **Start listening**, allow the
microphone, and speak. Wait for `[gen] ready` in the terminal before
starting (~2 minutes once models are cached).

Optional extras:

- **Real photos**: `export UNSPLASH_ACCESS_KEY=...` (free key from
  [unsplash.com/developers](https://unsplash.com/developers)) enables
  photo mode for "show me a photo of ..." requests. Without it those fall
  back to generated images.
- **Better animation**: `python convert_ltx13b.py` (one-time, ~30GB)
  converts the 13B video model; the app then uses it automatically instead
  of the 2B fallback.

## Architecture

```
browser mic (16kHz PCM over WebSocket)
  → energy-based utterance endpointing (speculative early transcription,
    rolling mid-sentence snapshots so visuals appear without pauses)
  → faster-whisper large-v3 (GPU)
  → Qwen router LLM (4-bit): mode + corrected/translated sentence as JSON
  → renderer: matplotlib (charts/diagrams/formulas) · Z-Image-Turbo FP8
    (scene stills) · LTX-Video distilled NF4 (image-to-video animation)
  → PNG/MP4 pushed to the page over the same WebSocket
```

## Swapping the speech engine

STT is one function boundary: audio chunks in, timed text out
(see `asr.py` / the transcribe step in the pipeline). The default
is faster-whisper large-v3 running locally. To wire a different
engine (an API-based one like Grok Voice, or any other STT):
implement the same interface — accept 16kHz PCM chunks, return
incremental transcripts — and point the pipeline at it. The rest
of the stack (routing, rendering, truth rules) is unchanged.
PRs wiring alternative engines are welcome.

New sentences preempt in-flight animations, so the display always chases
what you said last.

## Configuration

All settings are environment variables with working defaults — see
`.env.example` for the full annotated list. The most useful:

| Variable | Default | Meaning |
| --- | --- | --- |
| `UNSPLASH_ACCESS_KEY` | unset | Enables real-photo mode |
| `SCENE_MODEL` | `zimage` | Image model: `zimage` or `sdxl` |
| `SCENE_QUANT` | `fp8` | Image quantization: `fp8` or `nf4` |
| `ANIM_QUANT` | `nf4` | Video quantization: `nf4` or `fp8` |
| `ANIMATE_SCENES` | `1` | `0` = stills only (much less VRAM) |
| `PROMPT_LLM` | `Qwen/Qwen3.5-9B` | Router model id |
| `ASR_MODEL` | `large-v3` | faster-whisper model |
| `ASR_HINTS` | `TimeGravity` | Comma-separated vocabulary bias |

Smaller GPUs: set `ANIMATE_SCENES=0` and `SCENE_QUANT=nf4`, and use a
smaller `PROMPT_LLM` (e.g. a 2B instruct model). The stills-only pipeline
fits in roughly 20GB.

`brand.txt` holds branding rules injected into the router prompt; edit or
delete it to change or remove the branding behavior.

## Limitations (honest ones)

- Tuned on exactly one machine (RTX PRO 5000, 48GB, WSL2). Latency numbers
  elsewhere will differ; low-VRAM configs are functional but less tested.
- Sentence-to-still latency is ~2-3s and animation lands ~5s after that;
  continuous fast speech shows stills only (animations get preempted).
- The router is a 9B model: it occasionally picks the wrong mode; code
  guardrails catch the common cases (invented chart values, slides inside
  stories) but not everything.
- Image models misspell text — anything that must read correctly renders
  as a text card, not inside an image.
- `torch.compile` is disabled by default; enabling it under WSL2 killed
  the process during warmup in our testing.
- One session at a time: models are loaded once and shared; this is a
  personal presentation tool, not a multi-user server.
- The server listens on all network interfaces so the Windows browser can reach WSL; on shared networks, firewall port 8765 or bind to 127.0.0.1.

## License

MIT — see [LICENSE](LICENSE).

## Contact

Built by [timegravity](https://timegravity.ai). Bug reports and ideas via
the issue tracker.
