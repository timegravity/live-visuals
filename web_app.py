"""Live visual storytelling — browser mode.

Serves a page at http://localhost:8765. The browser (on Windows) captures
the microphone natively and streams 16kHz Int16 PCM over a WebSocket; the
server transcribes utterances, builds a visual prompt, generates a 2s clip
with LTX-Video, and pushes the encoded mp4 back to the page, which plays
it on loop until the next clip arrives.

This avoids WSLg PulseAudio entirely — the mic never touches Linux audio.
"""
import asyncio
import base64
import io
import json
import re
import queue
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from aiohttp import web, WSMsgType

from prompt_builder import PromptBuilder

SAMPLE_RATE = 16000
SILENCE_RMS = 0.008
MIN_SPEECH_S = 0.4  # short commands ("zoom in") must survive
END_SILENCE_S = 0.5
EARLY_FIRE_S = 0.25   # start transcribing this early into the silence,
                      # overlapping ASR with the remaining silence wait
MAX_UTTER_S = 7.0

WIDTH, HEIGHT, NUM_FRAMES, FPS = 704, 480, 25, 24  # 1s clips
CHAIN_RESET = 3  # fresh (unchained) generation every N clips to stop drift
DISTILLED_FILE = "ltxv-2b-0.9.6-distilled-04-25.safetensors"
REPO = "Lightricks/LTX-Video"
NEGATIVE = ("photorealistic, live-action footage, worst quality, "
            "inconsistent motion, blurry, jittery, distorted, "
            "nudity, nsfw, explicit content, gore")

STATIC = Path(__file__).parent / "static"


def put_latest(q: queue.Queue, item):
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    q.put(item)


class Broadcaster:
    """Thread-safe fanout of JSON messages to all connected websockets."""

    def __init__(self):
        self.clients = set()
        self.loop = None

    def send(self, payload: dict):
        if self.loop is None:
            return
        for ws in list(self.clients):
            asyncio.run_coroutine_threadsafe(self._safe_send(ws, payload),
                                             self.loop)

    @staticmethod
    async def _safe_send(ws, payload):
        try:
            await ws.send_json(payload)
        except Exception:
            pass


class Endpointer:
    """Energy-based utterance detection over incoming PCM chunks."""

    PROGRESS_EVERY_S = 4.0  # mid-speech visual cadence when not pausing

    def __init__(self, utter_q: queue.Queue):
        self.utter_q = utter_q
        self.speech = []
        self.silence_s = 0.0
        self.candidate_sent = False
        self.progress_at = 0.0  # speech seconds at last progress emit

    def feed(self, pcm: np.ndarray):
        chunk_s = len(pcm) / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(pcm ** 2))) if len(pcm) else 0.0
        if rms >= SILENCE_RMS:
            self.silence_s = 0.0
            self.candidate_sent = False
            self.speech.append(pcm)
        elif self.speech:
            self.silence_s += chunk_s
            self.speech.append(pcm)
        if not self.speech:
            return
        dur = sum(len(c) for c in self.speech) / SAMPLE_RATE
        if dur - self.silence_s < MIN_SPEECH_S:
            if self.silence_s >= END_SILENCE_S:
                self.speech, self.silence_s = [], 0.0
                self.candidate_sent = False
            return
        # rolling generation: during unbroken speech, emit a progress
        # snapshot every few seconds so visuals appear without a pause
        speech_s = dur - self.silence_s
        if speech_s - self.progress_at >= self.PROGRESS_EVERY_S:
            self.progress_at = speech_s
            put_latest(self.utter_q,
                       {"audio": np.concatenate(self.speech),
                        "final": False, "progress": True})
        # speculative early transcription while we wait out the silence
        if self.silence_s >= EARLY_FIRE_S and not self.candidate_sent:
            put_latest(self.utter_q,
                       {"audio": np.concatenate(self.speech), "final": False})
            self.candidate_sent = True
        if self.silence_s >= END_SILENCE_S or dur >= MAX_UTTER_S:
            put_latest(self.utter_q,
                       {"audio": np.concatenate(self.speech), "final": True})
            self.speech, self.silence_s = [], 0.0
            self.candidate_sent = False
            self.progress_at = 0.0


# live-tunable settings, updated from client config messages
CFG = {"english_only": False}

FUNCTION_WORDS = frozenset("""
a an the and or but so then now well okay ok yes no not is are was were be
been being am do does did doing have has had having what which who whom
this that these those i you he she it we they me him her us them my your
his its our their of in on at to for with from by about as into like
through after before over under again further once here there when where
why how all any both each few more most other some such only own same
than too very can will just should could would may might must shall
going gonna also thing things something anything actually basically
happened happening happen say said says see seen saw let lets us
yeah yep uh um hmm alright right saying talking telling speaking told
""".split())


BLOCKED_TERMS = frozenset("""
nude nudity naked nsfw porn pornographic sexual erotic gore gory
beheading dismember suicide self-harm
""".split())


def is_blocked(text: str) -> bool:
    """Pre-model safety filter: harmful requests never reach the router
    or any generator — dropped straight from the transcript."""
    words = {w.strip(".,!?'\"").lower() for w in text.split()}
    return bool(words & BLOCKED_TERMS)


def is_fragment(text: str) -> bool:
    """True if the sentence contains no content word worth illustrating."""
    words = [w.strip(".,!?'\"").lower() for w in text.split()]
    return all(w in FUNCTION_WORDS or not w for w in words)


def asr_worker(utter_q, text_q, bc: Broadcaster, stop: threading.Event):
    import os

    from faster_whisper import WhisperModel
    name = os.environ.get("ASR_MODEL", "large-v3")
    try:  # GPU large-v3-turbo: much better with accented English
        model = WhisperModel(name, device="cuda", compute_type="float16")
        print(f"[asr] ready ({name} on gpu)")
    except Exception as e:
        print(f"[asr] {name} on gpu failed ({e}); using small.en on cpu")
        model = WhisperModel("small.en", device="cpu", compute_type="int8")
        print("[asr] ready (small.en on cpu)")
    bc.send({"type": "ready", "stage": "asr"})
    PHANTOMS = ("see you in the next video", "thanks for watching",
                "please subscribe", "like and subscribe")

    # hotwords bias recognition toward these terms; unlike initial_prompt
    # they never leak into the transcript on silence
    ASR_HINTS = os.environ.get(
        "ASR_HINTS", "TimeGravity")

    def run_whisper(audio, task):
        # English-only switch pins the language: no auto-detect, so an
        # Indian English accent can't be mislabeled as Tamil
        lang = "en" if CFG["english_only"] else None
        segments, info = model.transcribe(audio, vad_filter=True,
                                          beam_size=1, task=task,
                                          language=lang,
                                          hotwords=ASR_HINTS)
        # drop segments whisper suspects are non-speech: guards against
        # hallucinated sentences when the mic picks up noise/silence
        kept = [s for s in segments
                if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0]
        text = " ".join(s.text.strip() for s in kept).strip()
        if any(p in text.lower() for p in PHANTOMS):
            print(f"[asr] dropped phantom: {text!r}")
            return "", info.language
        # whisper noise-hallucinations often loop one clause repeatedly
        words = text.lower().split()
        if len(words) >= 8:
            head = " ".join(words[:4])
            if text.lower().count(head) >= 3:
                print(f"[asr] dropped repetition loop: {text!r}")
                return "", info.language
        return text, info.language

    def hear(audio):
        """Native transcript only — the router translates non-English
        text itself via its "corrected" field. (A second whisper
        translate pass cost 3-5s of GPU contention per Tamil sentence
        and starved scene rendering.)"""
        native, lang = run_whisper(audio, "transcribe")
        if not native:
            return None
        if lang == "en":
            return {"en": native, "display": native}
        return {"en": native, "display": native, "foreign": True}

    cand_len, cand_text = 0, None
    last_pushed = None
    while not stop.is_set():
        try:
            item = utter_q.get(timeout=0.2)
        except queue.Empty:
            continue
        t0 = time.time()
        audio = item["audio"]
        if item.get("progress"):
            # rolling generation mid-speech: render what's been said so
            # far without waiting for a pause; the final pass refines it
            rec = hear(audio)
            cand_len, cand_text = len(audio), rec
            if (rec and len(rec["en"].split()) >= 4
                    and not is_fragment(rec["en"])
                    and rec["en"] != last_pushed):
                last_pushed = rec["en"]
                rec["partial"] = True
                print(f"[asr] {time.time()-t0:.1f}s (rolling): "
                      f"{rec['display']!r}")
                bc.send({"type": "subtitle", "text": rec["display"]})
                bc.send({"type": "status", "value": "generating"})
                put_latest(text_q, rec)
            continue
        if not item["final"]:
            # speculative: transcribe now, hope the final matches
            cand_len, cand_text = len(audio), hear(audio)
            continue
        # final utterance: reuse the candidate if only trailing silence
        # was added since it fired; otherwise speech resumed — redo.
        extra_s = (len(audio) - cand_len) / SAMPLE_RATE
        if cand_text is not None and 0 <= extra_s < 0.4:
            rec, how = cand_text, "cached"
        else:
            rec, how = hear(audio), "fresh"
        cand_len, cand_text = 0, None
        if rec is None or not rec["en"].split():
            continue
        if is_blocked(rec["en"]):
            print(f"[asr] blocked by safety pre-filter")
            continue
        if is_fragment(rec["en"]):
            print(f"[asr] skipped fragment: {rec['en']!r}")
            continue
        print(f"[asr] {time.time()-t0:.1f}s ({how}): {rec['display']!r}")
        bc.send({"type": "subtitle", "text": rec["display"]})
        bc.send({"type": "status", "value": "generating"})
        put_latest(text_q, rec)




def gen_worker(text_q, bc: Broadcaster, stop: threading.Event):
    import io
    import os

    from renderers import (SceneAnimator, SceneRenderer, render_chart,
                           render_diagram, render_text)

    prompts = PromptBuilder()
    animator = None
    if os.environ.get("ANIMATE_SCENES", "1") != "0":
        print("[gen] loading LTX for scene animation...")
        animator = SceneAnimator()
    print("[gen] loading SDXL-Turbo...")
    scenes = SceneRenderer()
    from collections import deque
    recent_modes = deque(maxlen=3)
    chart_store = {}  # label -> value, every figure the speaker dictated
    chart_unit = None  # unit of the current dataset (users, lakhs, %)
    print("[gen] ready")
    import faulthandler
    faulthandler.cancel_dump_traceback_later()
    bc.send({"type": "ready", "stage": "gen"})

    while not stop.is_set():
        try:
            rec = text_q.get(timeout=0.2)
        except queue.Empty:
            continue
        text, display = rec["en"], rec["display"]
        t0 = time.time()
        # explicit dataset reset by voice: "new chart" / "clear the chart"
        if ("new chart" in text.lower() or "clear the chart" in text.lower()
                or "clear chart" in text.lower()):
            chart_store.clear()
            print("[gen] chart store cleared by voice command")
        lowered = text.lower()
        # voice context reset: wipe story context, mode history, and
        # chart memory to start a fresh topic mid-talk
        if ("reset the context" in lowered or "reset context" in lowered
                or "clear the context" in lowered
                or "start a new topic" in lowered):
            prompts.history.clear()
            recent_modes.clear()
            chart_store.clear()
            print("[gen] context reset by voice command")
            bc.send({"type": "subtitle", "text": "— new topic —"})
            bc.send({"type": "status", "value": "listening"})
            continue
        # brand fast-path: company mentions show the real logo file —
        # unless numbers were spoken (those deserve a chart)
        if (("time gravity" in lowered or "timegravity" in lowered
                or "logo" in lowered)
                and not any(c.isdigit() for c in text)):
            from renderers import render_brand_logo
            png = render_brand_logo()
            print(f"[gen] brand logo in {time.time()-t0:.1f}s")
            bc.send({"type": "visual", "kind": "brand", "fmt": "png",
                     "b64": base64.b64encode(png).decode(),
                     "subtitle": display,
                     "gen_seconds": round(time.time() - t0, 1)})
            bc.send({"type": "status", "value": "listening"})
            continue
        # camera fast-path: short zoom commands magnify the CURRENT
        # visual in the browser instantly instead of re-rendering a
        # new image that merely looks closer
        if len(text.split()) <= 4:
            if re.search(r"\bzoom (in|out)\b", lowered):
                direction = "in" if "in" in lowered.split() else "out"
                print(f"[gen] camera: zoom {direction}")
                bc.send({"type": "camera", "value": direction})
                bc.send({"type": "status", "value": "listening"})
                continue
            if re.search(r"\breset (the )?(zoom|view|camera)\b", lowered):
                print("[gen] camera: reset")
                bc.send({"type": "camera", "value": "reset"})
                bc.send({"type": "status", "value": "listening"})
                continue
        spec = prompts.route(text)
        t_route = time.time() - t0
        mode = spec["mode"]
        # brand is always "timegravity" — one word — in every rendered
        # title or text, whatever the router wrote
        for _k in ("chart", "diagram", "text"):
            _sub = spec.get(_k)
            if isinstance(_sub, dict):
                for _f in ("title", "content"):
                    if isinstance(_sub.get(_f), str):
                        _sub[_f] = (_sub[_f]
                                    .replace("Time Gravity", "timegravity")
                                    .replace("TimeGravity", "timegravity"))
        # photo mode needs the Unsplash key; without it, route straight
        # to a generated scene instead of the exception-fallback churn
        if mode == "photo" and not (os.environ.get("UNSPLASH_ACCESS_KEY")
                            or os.path.exists("unsplash.key")):
            q = (spec.get("photo") or {}).get("query") or text
            print("[gen] photo unavailable -> scene")
            mode = "scene"
            spec = {"mode": "scene", "scene": {"prompt": q},
                    "corrected": spec.get("corrected")}
        corrected = (spec.get("corrected") or "").strip()
        if corrected and corrected != text:
            print(f"[gen] corrected: {text!r} -> {corrected!r}")
            # subtitle shows what the speaker meant, not the mishearing;
            # foreign sentences keep the native line + English from the
            # router: "native  ·  english"
            if rec.get("foreign"):
                display = (display.split("  ·  ")[0]
                           + "  ·  " + corrected)
            elif display == text:
                display = corrected
            elif "  ·  " in display:
                display = display.split("  ·  ")[0] + "  ·  " + corrected
            text = corrected
            bc.send({"type": "subtitle", "text": display})
        print(f"[gen] route={mode}: {spec}")
        # partial (mid-sentence) snapshots: slide-like modes wait for the
        # finished sentence. In data mode (charts/diagrams in play) the
        # current visual simply holds — no filler at all; in narrative
        # mode a context-summary scene bridges the gap.
        if rec.get("partial") and mode in ("chart", "diagram", "text"):
            data_mode = (mode in ("chart", "diagram")
                         or "chart" in recent_modes
                         or "diagram" in recent_modes)
            if data_mode:
                print(f"[gen] partial snapshot: {mode} deferred, holding")
                bc.send({"type": "status", "value": "listening"})
                continue
            anchor = (list(prompts.history)[-2:-1] or [text])[0]
            print("[gen] partial snapshot: text deferred, context summary")
            mode = "scene"
            spec = {"mode": "scene", "scene": {"prompt":
                    "continue illustrating exactly this moment of the "
                    "story, same subjects, no new elements: " + anchor}}
        # genre latch: mid-story (recent scenes, no spoken numbers),
        # slide-like modes are router mistakes — force back to scene.
        # Explicit morals stay text; everything else stays in the story.
        # formulas are sacred: never latch them into scenes, and the
        # image model must never try to paint one
        formula_like = bool(re.search(
            r"=|squared|cubed|square root|equation|formula|theorem",
            (((spec.get("text") or {}).get("content") or text)).lower()))
        slide_like = (mode in ("diagram", "chart")
                      or (mode == "text"
                          and not formula_like
                          and "moral" not in text.lower()
                          and "lesson" not in text.lower()))
        recent = list(recent_modes)
        in_business = "chart" in recent or "diagram" in recent
        explain_markers = ("explain", "life cycle", "lifecycle", "process",
                           "steps", "stages", "how it works", "flow")
        explaining = any(m in text.lower() for m in explain_markers) or any(
            m in h.lower() for h in prompts.history for m in explain_markers)
        if (slide_like and not in_business and not explaining
                and recent.count("scene") >= 2
                and not any(c.isdigit() for c in text)):
            print(f"[gen] genre latch: story context, {mode} -> scene")
            mode = "scene"
            spec = {"mode": "scene", "scene": {"prompt": text}}
        if mode == "skip":
            # skips are always honored: a sentence with no imagery
            # forced into a scene paints random scenery. The current
            # visual simply holds until real content arrives.
            bc.send({"type": "status", "value": "listening"})
            continue
        image = None
        try:
            if mode == "photo":
                from renderers import fetch_photo
                from PIL import Image, ImageOps
                raw = fetch_photo((spec.get("photo") or {}).get("query")
                                  or text)
                image = ImageOps.fit(
                    Image.open(io.BytesIO(raw)).convert("RGB"), (768, 512))
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                png = buf.getvalue()
            elif mode == "chart":
                MONTHS = {"jan": "January", "feb": "February",
                          "mar": "March", "apr": "April", "may": "May",
                          "jun": "June", "jul": "July", "aug": "August",
                          "sep": "September", "oct": "October",
                          "nov": "November", "dec": "December"}

                def norm(l):
                    l = str(l).strip()
                    m = re.match(r"(?i)^q(?:uarter)?\s*(\d)$", l)
                    if m:
                        return "Q" + m.group(1)
                    return MONTHS.get(l.lower()[:3], l) \
                        if l.lower()[:3] in MONTHS and len(l) <= 9 else l
                ch = dict(spec.get("chart") or {})
                if ch.get("title"):
                    ch["title"] = (ch["title"]
                                   .replace("Time Gravity", "timegravity")
                                   .replace("TimeGravity", "timegravity"))
                labels = [norm(l) for l in (ch.get("labels") or [])]
                values = ch.get("values") or []
                # truth test: only values literally spoken in this
                # sentence count — router-invented fills never pass.
                # Word-boundary match, so "0" can't ride inside "100".
                WORD_NUMS = {0: "zero", 1: "one", 2: "two", 3: "three",
                             4: "four", 5: "five", 6: "six",
                             7: "seven", 8: "eight", 9: "nine",
                             10: "ten", 20: "twenty", 30: "thirty",
                             40: "forty", 50: "fifty", 60: "sixty",
                             70: "seventy", 80: "eighty",
                             90: "ninety", 100: "hundred"}

                def was_spoken(v):
                    try:
                        iv = int(float(v))
                        # strip thousands separators: whisper writes
                        # "1,240" but the router emits 1240
                        low = text.lower().replace(",", "")
                        pats = {re.escape(str(v)), re.escape(str(iv))}
                        if iv in WORD_NUMS:
                            pats.add(WORD_NUMS[iv])
                        return any(
                            re.search(r"\b" + p + r"\b", low)
                            for p in pats)
                    except (TypeError, ValueError):
                        return False
                spoken = any(c.isdigit() for c in text)
                mixed = False
                if spoken and labels:
                    truthful = [(l, v) for l, v in zip(labels, values)
                                if v is not None and was_spoken(v)]
                    # metric switch (users -> lakhs): one chart must
                    # never mix datasets with different units. Only the
                    # SPOKEN unit counts — the router paraphrases units
                    # ("lakhs"/"INR"/"%") and that noise must not wipe
                    # the store. A sentence naming TWO unit families is
                    # a one-off comparison: render it, never store it.
                    UNIT_WORDS = (("lakh", "lakhs"), ("crore", "crores"),
                                  ("percent", "%"), ("%", "%"),
                                  ("user", "users"), ("rupee", "INR"),
                                  ("dollar", "USD"), ("customer", "users"))
                    spoken_units = {u for w, u in UNIT_WORDS
                                    if w in text.lower()}
                    mixed = len(spoken_units) > 1
                    if mixed:
                        print("[gen] mixed units in one sentence: "
                              "one-off chart, store untouched")
                    else:
                        spoken_unit = (next(iter(spoken_units))
                                       if spoken_units else None)
                        if (truthful and spoken_unit and chart_unit
                                and spoken_unit != chart_unit):
                            chart_store.clear()
                            print(f"[gen] chart store reset: unit "
                                  f"{chart_unit} -> {spoken_unit}")
                        if truthful and spoken_unit:
                            chart_unit = spoken_unit
                        for l, v in truthful:
                            chart_store[l] = v
                MONTH_ORDER = {m: i for i, m in enumerate(MONTHS.values())}
                if chart_store and all(k in MONTH_ORDER for k in chart_store):
                    # months always in calendar order
                    ordered = sorted(chart_store, key=MONTH_ORDER.get)
                    chart_store = {k: chart_store[k] for k in ordered}
                if chart_store and all(re.match(r"^Q\d$", k)
                                       for k in chart_store):
                    # quarters always in order
                    chart_store = {k: chart_store[k]
                                   for k in sorted(chart_store)}
                if chart_store and not mixed:
                    # charts render ONLY dictated data — expansion
                    # commands can't invent values for unspoken periods.
                    # If the router proposes a wider axis (e.g. "show all
                    # months"), keep its ordering with gaps for missing.
                    if set(chart_store) <= set(labels) and len(labels) > len(
                            chart_store):
                        ch["labels"] = labels
                        ch["values"] = [chart_store.get(l) for l in labels]
                    else:
                        ch["labels"] = list(chart_store.keys())
                        ch["values"] = list(chart_store.values())
                else:
                    # empty store: render only values spoken right now;
                    # a chart with zero spoken numbers holds instead of
                    # showing router-invented data
                    keep = [(l, v) for l, v in zip(labels, values)
                            if v is not None and was_spoken(v)]
                    if not keep:
                        print("[gen] chart held: no spoken values")
                        bc.send({"type": "status", "value": "listening"})
                        continue
                    ch["labels"] = [l for l, _ in keep]
                    ch["values"] = [v for _, v in keep]
                png = render_chart(ch)
            elif mode == "diagram":
                png = render_diagram(spec.get("diagram") or {})
            elif mode == "text":
                png = render_text(spec.get("text") or {})
            else:
                # per-genre art direction: stories get storybook warmth,
                # explanations get clean educational styling
                in_story = (recent.count("scene") >= 2
                            and not in_business and not explaining)
                genre = ("story" if in_story else
                         "explain" if (in_business or explaining) else None)
                image = scenes.render_image(
                    prompts.scene_prompt(spec, text, genre))
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                png = buf.getvalue()
        except Exception as e:
            print(f"[gen] {mode} render failed ({e}); scene fallback")
            mode = "scene"
            image = scenes.render_image(prompts.scene_prompt({}, text))
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            png = buf.getvalue()
        dt = time.time() - t0
        print(f"[gen] {mode} in {dt:.1f}s (route {t_route:.1f}s, "
              f"{len(png)//1024}KB)")
        recent_modes.append(mode)
        bc.send({"type": "visual", "kind": mode, "fmt": "png",
                 "b64": base64.b64encode(png).decode(),
                 "subtitle": display, "gen_seconds": round(dt, 1)})
        # progressive enhancement: animate the crisp still, then swap it in
        if (mode in ("scene", "photo") and animator is not None
                and image is not None and text_q.empty()):
            try:
                mp4 = animator.animate(
                    image, prompts.scene_prompt(spec, text),
                    abort=lambda: not text_q.empty())
                dt = time.time() - t0
                # a new sentence may have arrived while animating — its
                # visual wins; never overwrite it with the older clip
                if not text_q.empty():
                    print("[gen] animation dropped: newer visual pending")
                else:
                    print(f"[gen] animation in {dt:.1f}s "
                          f"({len(mp4)//1024}KB)")
                    bc.send({"type": "visual", "kind": mode, "fmt": "mp4",
                             "b64": base64.b64encode(mp4).decode(),
                             "subtitle": display,
                             "gen_seconds": round(dt, 1)})
            except animator.Aborted:
                # reclaim the aborted run's partial allocations —
                # fragmentation from repeated aborts slows every
                # later render to a crawl
                import torch
                torch.cuda.empty_cache()
                print("[gen] animation aborted: new sentence arrived")
            except Exception as e:
                print(f"[gen] animation failed ({e}); keeping still")
        bc.send({"type": "status", "value": "listening"})


async def index(request):
    return web.FileResponse(STATIC / "index.html")


async def logo(request):
    from renderers import LOGO_FILE
    return web.FileResponse(LOGO_FILE)


async def convert(request):
    """webm session recording -> H.264/AAC mp4 (editable everywhere)."""
    import asyncio as aio
    import imageio_ffmpeg
    data = await request.read()
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
        f.write(data)
        src = f.name
    dst = src.replace(".webm", ".mp4")
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    p = await aio.create_subprocess_exec(
        ff, "-y", "-i", src, "-c:v", "libx264", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
        dst, stdout=aio.subprocess.DEVNULL, stderr=aio.subprocess.DEVNULL)
    await p.wait()
    try:
        if p.returncode != 0:
            return web.Response(status=500, text="conversion failed")
        return web.FileResponse(
            dst, headers={"Content-Disposition":
                          'attachment; filename="timegravity-session.mp4"'})
    finally:
        Path(src).unlink(missing_ok=True)


def make_ws_handler(utter_q, bc: Broadcaster):
    async def ws_handler(request):
        ws = web.WebSocketResponse(max_msg_size=4 * 2 ** 20)
        await ws.prepare(request)
        bc.clients.add(ws)
        print(f"[ws] client connected ({len(bc.clients)} total)")
        ep = Endpointer(utter_q)
        frames, rms_acc = 0, 0.0
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    pcm = np.frombuffer(msg.data, dtype=np.int16)
                    f32 = pcm.astype(np.float32) / 32768.0
                    frames += 1
                    if frames == 1:
                        print("[ws] audio stream started")
                    rms_acc += float(np.sqrt((f32 ** 2).mean()))
                    if frames % 60 == 0:
                        print(f"[ws] mic rms ~{rms_acc / 60:.4f}")
                        rms_acc = 0.0
                    ep.feed(f32)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        cfg = json.loads(msg.data)
                    except ValueError:
                        continue
                    if cfg.get("type") == "config":
                        CFG["english_only"] = bool(
                            cfg.get("english_only"))
                        print(f"[ws] config: english_only="
                              f"{CFG['english_only']}")
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            bc.clients.discard(ws)
            print("[ws] client disconnected")
        return ws
    return ws_handler


def main():
    # Claim the port BEFORE loading any models: a second instance must
    # die instantly, not become a zombie holding 30GB of VRAM in daemon
    # threads after the bind fails.
    import socket
    guard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    guard.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        guard.bind(("0.0.0.0", 8765))
    except OSError:
        raise SystemExit("port 8765 already in use — server already "
                         "running; refusing to double-load models")
    guard.close()

    # Dump all thread stacks periodically until startup completes, so a
    # load hang shows where it is stuck (ptrace debuggers need sudo here).
    # kill -USR1 <pid> dumps stacks on demand at any time.
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1)
    faulthandler.dump_traceback_later(90, repeat=True)

    # Pre-import heavy ML libs in the main thread: transformers' lazy
    # module loader is not thread-safe, and the asr/gen threads would
    # otherwise race it during startup.
    import transformers  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401

    utter_q, text_q = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
    bc = Broadcaster()
    stop = threading.Event()
    threading.Thread(target=asr_worker, args=(utter_q, text_q, bc, stop),
                     daemon=True).start()
    threading.Thread(target=gen_worker, args=(text_q, bc, stop),
                     daemon=True).start()

    app = web.Application(client_max_size=2 * 1024 ** 3)
    app.router.add_get("/", index)
    app.router.add_get("/logo.png", logo)
    app.router.add_post("/convert", convert)
    app.router.add_get("/ws", make_ws_handler(utter_q, bc))

    async def on_startup(app):
        bc.loop = asyncio.get_running_loop()
    app.on_startup.append(on_startup)

    print("open http://localhost:8765 in your Windows browser")
    web.run_app(app, host="0.0.0.0", port=8765, print=None)


if __name__ == "__main__":
    main()
