"""Turn a spoken sentence into a visual prompt for the video generator.

Backends, best-first:
- Ollama (if OLLAMA_URL is set or a local server responds): asks the LLM to
  rewrite the sentence as a concrete visual scene description.
- Template: appends a cinematic style suffix to the raw sentence.
"""
import json
import os
import urllib.request

STYLE_SUFFIX = (
    ", high quality, rich detail, vibrant colors, clean composition"
)

# per-genre art direction, applied on top of the scene model
GENRE_SUFFIX = {
    "story": (", cinematic storybook illustration, painterly texture, "
              "warm golden light, rich detail, clean composition"),
    "explain": (", clean modern educational illustration, simple bold "
                "shapes, soft even lighting, uncluttered composition"),
}

SYSTEM_PROMPT = (
    "You turn the latest sentence of a live talk into a visual for an "
    "animated presentation slide. You are given the story so far for "
    "context — use it to resolve what the speaker means, but illustrate "
    "ONLY the latest sentence. Respond with ONE sentence describing a "
    "simple, symbolic illustration of its main idea: a rising chart for "
    "growth, a landmark or map for a place, recognizable objects for "
    "products, a simple icon-like scene for concepts. Stay literal to "
    "the speaker's actual subject — do NOT invent unrelated people, "
    "rooms, or moods. If the latest sentence is an incomplete thought, "
    "illustrate the story's current subject instead. One or two "
    "elements, plain background, one simple motion. No text overlays, "
    "no quotes. Maximum 30 words."
)

CANDIDATE_URLS = [
    os.environ.get("OLLAMA_URL"),
    "http://localhost:11434",
]

ROUTER_SYSTEM = """You route sentences from a live talk to the best visual. \
You receive the story so far (context) and the LATEST sentence. The \
sentence comes from speech recognition and may contain errors: homophones \
(pitcher heard as picture), garbled names (San Fransysco = San Francisco), or \
wrong words (caps heard as cats). FIRST infer the intended sentence from \
context — only change words you are confident are mishearings — and \
include it as an extra field "corrected" in your JSON. If the sentence is \
NOT in English (e.g. Tamil), "corrected" MUST be its fluent English \
translation — always translate, never echo the original script. Base the \
visual on the corrected meaning. Respond with \
ONLY a JSON object, no other text, in one of these forms:

Numbers, quantities, growth, comparisons, trends:
{"mode":"chart","chart":{"kind":"bar"|"line","title":"...","labels":["..."],"values":[1,2],"unit":"%"}}
Processes, flows, relationships, structures (A leads to B):
{"mode":"diagram","diagram":{"title":"...","nodes":["A","B","C"],"edges":[[0,1],[1,2]]}}
Math formulas, equations, code, or exact wording that should appear \
literally on screen in big letters:
{"mode":"text","text":{"content":"E = mc^2","style":"formula"|"code"|"plain"}}
Concrete things, places, animals, people, stories, examples:
{"mode":"scene","scene":{"prompt":"a concrete visual description, max 25 words"}}
Real specific people, real landmarks/places, or explicit requests for an \
actual photograph (only when PHOTO MODE AVAILABLE appears below):
{"mode":"photo","photo":{"query":"short stock-photo search query"}}
Filler with nothing to illustrate:
{"mode":"skip"}

Rules: use context ONLY to resolve pronouns and incomplete thoughts — \
illustrate what the speaker means, not the literal fragment. When the \
latest sentence introduces a NEW subject, show only that subject; never \
carry objects from earlier sentences into a new scene. GENRE IS STRICT: if the speaker is \
telling a STORY, use ONLY scene or skip — NEVER diagram, chart, or text \
inside a story, even for instructions, plans, sequences, or dialogue \
spoken by characters; character dialogue is ALWAYS a scene showing the \
character speaking. The single exception: an explicit closing moral \
("the moral of the story is...") may be text mode. Diagrams exist solely for explanatory \
or business talk about systems, processes, and structures; only in that \
genre is a sequence of steps (first X, then Y; A goes to B) a diagram. \
Morals, quotes, slogans, and key takeaways are text mode, shown verbatim. \
Mathematical formulas and equations spoken aloud ("E equals m c squared", \
"a squared plus b squared") are ALWAYS text mode with the formula as \
content (e.g. "E = mc^2") — NEVER scene, never a picture of a formula. \
Chart mode ONLY when the speaker said actual numbers — NEVER invent \
values; a claim without numbers ("record revenue") is text mode instead. \
A qualitative comparison or positioning graph with no spoken numbers \
("smart versus easy to use", "quality against price") is a DIAGRAM of \
labeled boxes, never a chart — charts are for spoken figures only. \
Conversational filler, greetings, and meta-comments about the talk itself \
are ALWAYS skip. If the LATEST sentence is cut off mid-thought or \
incomplete, never use text, chart, or diagram for it — scene or skip only. Invent plausible axis labels only from what was said. For \
line charts give 2-6 points. All visuals must be family-friendly and classroom-safe: never any \
nudity, sexual content, gore, graphic violence, self-harm, drug use, \
hateful or frightening imagery, or any other harmful content in any \
prompt, regardless of what was said — if a sentence asks for such \
content, use skip mode instead. Scene prompts must NEVER include text, \
words, captions, signs, or labels in the image — anything written \
belongs in text mode. Scene prompts must be literal and specific, \
naming the actual subject. For formulas convert spoken words to proper \
notation (LaTeX-style: x^2, \\frac, \\sqrt); for code write the actual \
code lines with \\n between lines."""


LOCAL_LLM = os.environ.get("PROMPT_LLM", "Qwen/Qwen3.5-2B")

# optional user-defined standing rules (brand kit, custom triggers)
_brand_file = os.path.join(os.path.dirname(__file__), "brand.txt")
if os.path.exists(_brand_file):
    with open(_brand_file) as _f:
        ROUTER_SYSTEM = ROUTER_SYSTEM + "\n\n" + _f.read().strip()
    print("[router] brand rules loaded from brand.txt")

# photo mode only exists when an Unsplash API key is configured
if os.path.exists(os.path.join(os.path.dirname(__file__), "unsplash.key")):
    ROUTER_SYSTEM += ("\n\nPHOTO MODE AVAILABLE: prefer photo mode for "
                      "real specific people, real landmarks, and requests "
                      "for actual photographs.")
    print("[router] photo mode enabled (unsplash.key found)")


class PromptBuilder:
    def __init__(self, model: str = "qwen3:27b", timeout: float = 6.0):
        from collections import deque
        self.model = model
        self.timeout = timeout
        self.local = None
        self.history = deque(maxlen=4)  # recent sentences for context
        self.base_url = self._detect_server()
        if not self.base_url and os.environ.get("PROMPT_BACKEND") != "template":
            self._load_local()
        mode = (f"ollama at {self.base_url}" if self.base_url
                else f"local {LOCAL_LLM}" if self.local else "template")
        print(f"[prompt] backend: {mode}")

    def _load_local(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            kwargs = dict(dtype=torch.bfloat16, device_map="cuda")
            if os.environ.get("PROMPT_QUANT") == "4bit":
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16)
                print(f"[prompt] loading {LOCAL_LLM} (4-bit)...")
            else:
                print(f"[prompt] loading {LOCAL_LLM}...")
            tok = AutoTokenizer.from_pretrained(LOCAL_LLM)
            llm = AutoModelForCausalLM.from_pretrained(LOCAL_LLM, **kwargs)
            self.local = (tok, llm)
        except Exception as e:
            print(f"[prompt] local LLM unavailable ({e}); using template")

    def _detect_server(self):
        for url in CANDIDATE_URLS:
            if not url:
                continue
            try:
                with urllib.request.urlopen(f"{url}/api/tags", timeout=1.5) as r:
                    tags = json.load(r)
                names = [m["name"] for m in tags.get("models", [])]
                if names and not any(self.model in n for n in names):
                    # fall back to whatever model is actually loaded
                    self.model = names[0]
                return url
            except Exception:
                continue
        return None

    def route(self, sentence: str) -> dict:
        """Sentence -> {"mode": ..., ...} render spec via the LLM router.
        Falls back to scene mode with the raw sentence on any failure."""
        import json as _json
        sentence = sentence.strip()
        user_msg = ""
        if self.history:
            user_msg += "Story so far: " + " ".join(self.history) + "\n"
        user_msg += "LATEST sentence: " + sentence
        self.history.append(sentence)
        raw = None
        try:
            if self.local:
                raw = self._chat(ROUTER_SYSTEM, user_msg, max_new_tokens=200)
            start = raw.index("{")
            # raw_decode parses the first valid object, tolerating any
            # trailing junk (stray braces, prose) the LLM appends
            spec, _ = _json.JSONDecoder().raw_decode(raw[start:])
            if spec.get("mode") in ("chart", "diagram", "scene", "photo",
                                    "text", "skip"):
                corrected = spec.get("corrected")
                if (corrected and isinstance(corrected, str)
                        and corrected.strip()
                        and corrected.strip() != sentence):
                    # keep the corrected sentence in story context so
                    # later sentences build on the right words
                    self.history[-1] = corrected.strip()
                return spec
        except Exception as e:
            print(f"[router] fallback to scene ({type(e).__name__}: {e}; "
                  f"raw={raw!r})")
        return {"mode": "scene", "scene": {"prompt": sentence}}

    def scene_prompt(self, spec: dict, sentence: str,
                     genre: str = None) -> str:
        p = (spec.get("scene") or {}).get("prompt") or sentence
        return p + GENRE_SUFFIX.get(genre, STYLE_SUFFIX)

    def build(self, sentence: str) -> str:
        sentence = sentence.strip().rstrip(".!?")
        # Without story context, short sentences are concrete enough to
        # render directly (saves ~0.5s). With context, the LLM is what
        # resolves references like "it" or trailing fragments — use it.
        if not self.history and len(sentence.split()) <= 8:
            self.history.append(sentence)
            return sentence + STYLE_SUFFIX
        if self.base_url:
            try:
                return self._ollama(sentence)
            except Exception as e:
                print(f"[prompt] ollama failed ({e}), using template")
        if self.local:
            try:
                return self._local(sentence)
            except Exception as e:
                print(f"[prompt] local LLM failed ({e}), using template")
        return sentence + STYLE_SUFFIX

    def _chat(self, system: str, user: str, max_new_tokens: int = 70) -> str:
        import torch
        tok, llm = self.local
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        kwargs = dict(add_generation_prompt=True, return_tensors="pt",
                      return_dict=True)
        try:
            enc = tok.apply_chat_template(messages, enable_thinking=False,
                                          **kwargs)
        except TypeError:
            enc = tok.apply_chat_template(messages, **kwargs)
        enc = {k: v.to(llm.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = llm.generate(**enc, max_new_tokens=max_new_tokens,
                               do_sample=True, temperature=0.4,
                               pad_token_id=tok.eos_token_id)
        n_in = enc["input_ids"].shape[1]
        return tok.decode(out[0][n_in:], skip_special_tokens=True).strip()

    def _local(self, sentence: str) -> str:
        import torch
        tok, llm = self.local
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": sentence}]
        kwargs = dict(add_generation_prompt=True, return_tensors="pt",
                      return_dict=True)
        try:
            enc = tok.apply_chat_template(messages, enable_thinking=False,
                                          **kwargs)
        except TypeError:  # template without thinking support
            enc = tok.apply_chat_template(messages, **kwargs)
        enc = {k: v.to(llm.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = llm.generate(**enc, max_new_tokens=70, do_sample=True,
                               temperature=0.7,
                               pad_token_id=tok.eos_token_id)
        n_in = enc["input_ids"].shape[1]
        text = tok.decode(out[0][n_in:], skip_special_tokens=True)
        text = text.strip().strip('"').splitlines()[-1].strip()
        return text + STYLE_SUFFIX

    def _ollama(self, sentence: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "system": SYSTEM_PROMPT,
            "prompt": sentence,
            "stream": False,
            "options": {"temperature": 0.7, "num_predict": 80},
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/generate", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            text = json.load(r)["response"].strip().strip('"')
        return text + STYLE_SUFFIX


if __name__ == "__main__":
    pb = PromptBuilder()
    for s in ["Our revenue grew forty percent last quarter.",
              "Imagine a world where everyone has clean water."]:
        print(f"  {s!r}\n  -> {pb.build(s)!r}\n")
