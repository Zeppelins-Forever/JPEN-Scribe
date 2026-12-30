"""Optional: let an AI service do the translation and/or speech recognition instead of the built-in local models.

Two kinds of API are supported: "openai" (OpenAI itself and the many services that copy its API) and "ollama"
(Ollama's own API; its OpenAI-style one can't set the context size, so long prompts would be cut off silently).
Services differ in which options they accept, so requests start complete and drop whatever a service refuses.
"""

import io
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import urlparse

import httpx

from . import config
from .errors import Cancelled, ScribeError
from .llm import ChatClient, Refused, StreamFn

log = logging.getLogger(__name__)
SERVICE = "service"  # stands for "the service set up in the app" wherever a model key is expected
KEYS_PATH = config.PATH.with_name("api-keys.json")
_session_keys: dict[str, str] = {}  # keys the user chose not to save


# ---------------------------------------------------------------- which services

@dataclass(frozen=True)
class Preset:
    label: str
    url: str
    guide: str           # setup steps, shown in the setup window
    kind: str = "openai"  # "openai" or "ollama"
    env: str = ""        # environment variable that may hold the key
    model: str = ""      # a sensible first choice, where one is stable enough to name


_OTHER = ("For any service or program with an **OpenAI-compatible** API, such as OpenRouter, vLLM or llama.cpp's "
          "server. Its documentation calls the address the *base URL*; it usually ends in `/v1`. Leave the key empty "
          "if it doesn't need one.")

TRANSLATE_PRESETS: dict[str, Preset] = {
    "openai": Preset(
        "OpenAI (the models behind ChatGPT)", "https://api.openai.com/v1",
        "1. Create a key at **platform.openai.com/api-keys** and paste it below.\n"
        "2. Add credit under *Billing* there. A ChatGPT subscription **doesn't** include this; it's paid separately, "
        "by use.\n3. Press **Check connection**, then choose a model.", env="OPENAI_API_KEY"),
    "anthropic": Preset(
        "Anthropic (Claude)", "https://api.anthropic.com/v1",
        "1. Create a key at **platform.claude.com** (*API keys*) and paste it below.\n"
        "2. Add credit under *Billing* there. A Claude subscription **doesn't** include this; it's paid separately, "
        "by use.\n3. Press **Check connection**, then choose a model.", env="ANTHROPIC_API_KEY"),
    "ollama-cloud": Preset(
        "Ollama Cloud", "https://ollama.com",
        "1. Create a key at **ollama.com/settings/keys** and paste it below.\n"
        "2. Press **Check connection**, then choose a model.", kind="ollama", env="OLLAMA_API_KEY"),
    "ollama": Preset(
        "Ollama on this computer or your network", "http://localhost:11434",
        "1. Install Ollama and get a model, for example `ollama pull gemma4:12b`.\n"
        "2. Press **Check connection**, then choose it. No key is needed.\n\n"
        "For Ollama on another computer, change `localhost` to its address.", kind="ollama"),
    "custom": Preset("Another OpenAI-compatible service", "", _OTHER, env="JPEN_SCRIBE_API_KEY"),
}

SPEECH_PRESETS: dict[str, Preset] = {
    "openai": Preset(
        "OpenAI", "https://api.openai.com/v1", TRANSLATE_PRESETS["openai"].guide, env="OPENAI_API_KEY",
        model="gpt-transcribe"),
    "groq": Preset(
        "Groq (Whisper)", "https://api.groq.com/openai/v1",
        "1. Create a key at **console.groq.com/keys** and paste it below.\n"
        "2. Press **Check connection**.", env="GROQ_API_KEY", model="whisper-large-v3"),
    "custom": Preset("Another OpenAI-compatible service", "", _OTHER + " It must offer `/audio/transcriptions`.",
                     env="JPEN_SCRIBE_API_KEY"),
}
PRESETS = {"translate": TRANSLATE_PRESETS, "speech": SPEECH_PRESETS}


@dataclass(frozen=True)
class Service:
    purpose: str  # "translate" or "speech"
    preset: str
    url: str
    model: str
    key: str = field(default="", repr=False)  # never shown or logged

    @property
    def kind(self) -> str:
        return PRESETS[self.purpose][self.preset].kind

    @property
    def host(self) -> str:
        return urlparse(self.url).netloc or self.url

    @property
    def name(self) -> str:
        return f"{self.model} via {self.host}"

    @property
    def is_local(self) -> bool:
        return (urlparse(self.url).hostname or "") in ("localhost", "127.0.0.1", "::1")


def clean_url(url: str, kind: str) -> str:
    url = url.strip().rstrip("/")
    if url and "://" not in url:
        url = ("http://" if re.match(r"(localhost|[\d.]+|\[)", url) else "https://") + url
    if kind == "ollama":
        return re.sub(r"/(v1|api)$", "", url)
    return url + "/v1" if url and not urlparse(url).path else url


# ---------------------------------------------------------------- settings and keys

def _origin(url: str) -> str:
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}".lower()


def _read_keys() -> dict:
    try:
        return json.loads(KEYS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def find_key(purpose: str, preset: str, url: str) -> str:
    """The key for this address: typed earlier, saved, or from the preset's environment variable. Keys are tied to
    the address they were entered for, so changing the address never sends a key somewhere else."""
    origin, p = _origin(url), PRESETS[purpose][preset]
    known = _session_keys.get(origin) or _read_keys().get(origin)
    if known:
        return known
    return os.environ.get(p.env, "") if p.env and (not p.url or _origin(p.url) == origin) else ""


def store_key(url: str, key: str, remember: bool) -> None:
    origin, saved = _origin(url), _read_keys()
    _session_keys[origin] = key
    if remember and key:
        saved[origin] = key
    elif origin in saved:
        del saved[origin]
    else:
        return
    KEYS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = KEYS_PATH.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2)  # readable by this user only
    os.replace(tmp, KEYS_PATH)


def is_saved(url: str) -> bool:
    return _origin(url) in _read_keys()


def load(cfg: dict, purpose: str) -> Service | None:
    """The service set up earlier for this purpose, or None."""
    c = cfg.get(f"{purpose}_service")
    if not isinstance(c, dict) or c.get("preset") not in PRESETS[purpose] or not c.get("url") or not c.get("model"):
        return None
    return Service(purpose, c["preset"], c["url"], c["model"], find_key(purpose, c["preset"], c["url"]))


def remember(cfg: dict, s: Service) -> None:
    cfg[f"{s.purpose}_service"] = {"preset": s.preset, "url": s.url, "model": s.model}


# ---------------------------------------------------------------- talking to a service

class _Remote:
    """What the translation and speech clients share: sign-in, waiting when busy, and clear errors."""
    waits: tuple = (2, 5, 15, 30, 60)  # seconds between tries when a service is busy or briefly unreachable
    longest_wait = 120.0               # even if the service asks for more

    def hurry(self):
        """For checks, where someone is waiting for the answer."""
        self.waits, self.longest_wait = (1, 3), 5.0
        return self
    service: Service
    cancelled: Callable[[], bool]

    def _headers(self) -> dict:
        h = {"Authorization": f"Bearer {self.service.key}"} if self.service.key else {}
        if self.service.preset == "anthropic":  # only needed for listing models
            h |= {"x-api-key": self.service.key, "anthropic-version": "2023-06-01"}
        return h

    def _patiently(self, call: Callable, adapt: Callable[[str], bool]):
        """Run `call`, adapting to refused options and waiting out rate limits and outages."""
        tries = adapted = 0
        while True:
            wait = None
            try:
                return call()
            except Refused as e:
                if e.status in (400, 422) and adapted < 8 and adapt(e.body.lower()):
                    adapted += 1
                    log.info("%s refused an option, trying without it: %s", self.service.host, e.body[:300])
                    continue
                busy = e.status in (408, 409, 429) or e.status >= 500
                if not busy or re.search(r"insufficient_quota|billing|credit", e.body, re.I) or tries >= len(self.waits):
                    raise self._explain(e) from e
                wait = e.retry_after
            except httpx.ConnectError as e:
                if self.service.is_local or tries >= len(self.waits):
                    raise ScribeError(f"Can't connect to {self.service.host}.",
                                      "Check that it's running, and that the address and your connection are right.",
                                      fatal=True) from e
            except httpx.HTTPError as e:
                if tries >= len(self.waits):
                    raise ScribeError(f"Lost the connection to {self.service.host}.", f"{type(e).__name__}: {e}") from e
            wait = min(self.longest_wait, wait or self.waits[tries])
            tries += 1
            log.warning("%s is busy or unreachable; waiting %.0fs (try %d)", self.service.host, wait, tries)
            until = time.time() + wait
            while time.time() < until:
                if self.cancelled():
                    raise Cancelled()
                time.sleep(0.2)

    def _explain(self, e: Refused) -> ScribeError:
        host, detail = self.service.host, _error_text(e.body)
        if e.status in (401, 403):
            return ScribeError(f"{host} didn't accept the API key.", detail, fatal=True)
        if e.status == 402 or re.search(r"insufficient_quota|billing|credit", e.body, re.I):
            return ScribeError(f"Your {host} account is out of credit or over its limit.", detail, fatal=True)
        if e.status == 404 and not self.service.model:
            return ScribeError(f"{host} answered, but there's no AI service at that address.",
                               "Check it against the service's documentation; it usually ends in /v1.", fatal=True)
        if e.status == 404:
            hint = f"\nIf it isn't downloaded yet, run: ollama pull {self.service.model}" \
                if self.service.preset == "ollama" else ""
            return ScribeError(f"{host} doesn't have the model '{self.service.model}', or the address is wrong.",
                               detail + hint, fatal=True)
        if e.status == 429 or e.status >= 500:
            return ScribeError(f"{host} is busy, or you've reached its rate limit ({e.status}). Try again later.", detail)
        return ScribeError(f"{host} refused the request ({e.status}).", detail)


def _error_text(body: str) -> str:
    try:
        d = json.loads(body)
        err = d.get("error", d) if isinstance(d, dict) else d
        return str(err.get("message", err) if isinstance(err, dict) else err)[:500]
    except json.JSONDecodeError:
        return re.sub(r"<[^>]+>|\s+", " ", body).strip()[:300]


def _check_response(r: httpx.Response) -> None:
    if r.status_code >= 400:
        r.read()
        raise Refused(r)


def _closed(schema: dict) -> dict:
    """The same JSON schema with "no other fields" spelled out, which strict services insist on."""
    if not isinstance(schema, dict):
        return schema
    out = {k: {n: _closed(p) for n, p in v.items()} if k == "properties" else _closed(v) if k == "items" else v
           for k, v in schema.items()}
    return out | {"additionalProperties": False} if out.get("type") == "object" else out


class OpenAIChat(_Remote, ChatClient):
    path = "/chat/completions"  # a service's address already includes the /v1
    context = 32768     # these models all have far more; this only keeps replies to a sensible size
    max_reply = 16000

    def __init__(self, service: Service):
        ChatClient.__init__(self, service.url)
        self.service = service
        self.http.headers.update(self._headers())
        self.refused: set[str] = set()  # options this service doesn't accept
        self.max_name = "max_completion_tokens" if service.preset == "openai" else "max_tokens"

    # the parts of LMStudio's interface that the pipeline uses
    def is_loaded(self, model: str) -> bool:
        return True

    def unload(self, model: str) -> None:
        pass

    def models(self) -> list[str]:
        r = self._patiently(lambda: self._get("/models"), lambda text: False)
        return sorted(str(m["id"]) for m in r.get("data") or [] if m.get("id"))

    def _get(self, path: str) -> dict:
        r = self.http.get(self.url + path)
        _check_response(r)
        try:
            return r.json()
        except json.JSONDecodeError as e:
            raise ScribeError(f"{self.service.host} answered, but not like an AI service.",
                              "Check the address; it usually ends in /v1.") from e

    def _messages(self, system: str, user: str, schema: dict) -> list[dict]:
        # Said in words too, because some services accept a schema but quietly ignore it.
        system += ("\n\nReply with only a JSON object that matches this JSON Schema, and no other text:\n"
                   + json.dumps(schema, ensure_ascii=False))
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _body(self, model, system, user, schema, max_tokens, temperature, think) -> dict:
        body = {
            "model": model, "messages": self._messages(system, user, schema), "temperature": temperature,
            self.max_name: min(max_tokens, self.max_reply), "stream": True, "stream_options": {"include_usage": True},
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "result", "strict": True, "schema": _closed(schema)}},
        }
        if not think:
            body["reasoning_effort"] = "none"
        return {k: v for k, v in body.items() if k not in self.refused}

    def _complete(self, *request, stream: StreamFn | None):
        return self._patiently(lambda: self._stream(self._body(*request), stream), self._adapt)

    def _adapt(self, text: str) -> bool:
        """Learn from an error message (lower case). True if it's worth trying again."""
        unknown = re.search(r"unsupported|not support|unrecognized|unknown|unexpected|extra|not permitted|instead", text)
        if self.max_name == "max_tokens" and "max_completion_tokens" in text and unknown:
            self.max_name = "max_completion_tokens"
            return True
        if self.max_name == "max_completion_tokens" and "max_completion_tokens" in text and unknown:
            self.max_name = "max_tokens"
            return True
        if "token" in text and re.search(r"too large|at most|maximum|exceed|context", text) and self.max_reply > 2048:
            self.max_reply = max(2048, self.max_reply // 2)
            return True
        for option, words in (("temperature", "temperature"), ("stream_options", "stream_options"),
                              ("reasoning_effort", "reasoning|thinking"),
                              ("response_format", "response_format|json_schema|structured|schema")):
            if option not in self.refused and re.search(words, text):
                self.refused.add(option)
                return True
        return False


class OllamaChat(OpenAIChat):
    path = "/api/chat"

    def __init__(self, service: Service):
        super().__init__(service)
        self.cloud = _origin(service.url) == "https://ollama.com" or service.model.endswith("cloud")
        if not self.cloud:
            self.context = self.max_reply = ChatClient.context  # the same as in LM Studio: small enough for home GPUs

    def models(self) -> list[str]:
        r = self._patiently(lambda: self._get("/api/tags"), lambda text: False)
        return sorted(str(m["name"]) for m in r.get("models") or [] if m.get("name"))

    def unload(self, model: str) -> None:
        if self.cloud:
            return
        try:  # give the memory back now; the next file's speech step needs it
            self.http.post(self.url + "/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)
        except httpx.HTTPError as e:
            log.warning("couldn't unload %s: %s", model, e)

    def _body(self, model, system, user, schema, max_tokens, temperature, think) -> dict:
        options = {"temperature": temperature, "num_predict": min(max_tokens, self.max_reply)}
        body = {"model": model, "messages": self._messages(system, user, schema), "stream": True, "options": options}
        if not self.cloud:  # Ollama Cloud doesn't take schemas, and uses each model's full context by itself
            options["num_ctx"] = self.context
            body["format"] = schema
        if not think:
            body["think"] = False
        return {k: v for k, v in body.items() if k not in self.refused}

    def _adapt(self, text: str) -> bool:
        for option, words in (("think", "think"), ("format", "format|schema|structured")):
            if option not in self.refused and re.search(words, text):
                self.refused.add(option)
                return True
        return False

    def _chunk(self, line: str) -> dict | None:
        """One line of Ollama's stream, in the same shape as an OpenAI chunk."""
        if not line.strip():
            return None
        d = json.loads(line)
        if d.get("error"):
            return {"error": d["error"]}
        m = d.get("message") or {}
        out = {"choices": [{"delta": {"content": m.get("content"), "reasoning": m.get("thinking")},
                            "finish_reason": d.get("done_reason") if d.get("done") else None}]}
        if d.get("done"):
            out["usage"] = {"prompt_tokens": d.get("prompt_eval_count"), "completion_tokens": d.get("eval_count")}
        return out


def chat_client(service: Service) -> OpenAIChat:
    return OllamaChat(service) if service.kind == "ollama" else OpenAIChat(service)


class SpeechClient(_Remote):
    parallel = 4  # pieces sent at the same time

    def __init__(self, service: Service, cancelled: Callable[[], bool] = lambda: False):
        self.service, self.cancelled = service, cancelled
        self.http = httpx.Client(timeout=httpx.Timeout(15.0, read=300.0, write=120.0), headers=self._headers())
        # OpenAI's newest model takes a list of languages, everything else a single one.
        self.language = "languages[]" if "gpt-transcribe" in service.model else "language"
        self.format = True

    models, _get = OpenAIChat.models, OpenAIChat._get

    @property
    def url(self) -> str:
        return self.service.url

    def transcribe(self, audio, rate: int) -> str:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, audio, rate, format="WAV", subtype="PCM_16")

        def call() -> str:
            data = {"model": self.service.model} | ({self.language: "ja"} if self.language else {}) \
                | ({"response_format": "json"} if self.format else {})
            r = self.http.post(self.url + "/audio/transcriptions", data=data,
                               files={"file": ("audio.wav", buf.getvalue(), "audio/wav")})
            _check_response(r)
            try:
                d = r.json()
                return str(d.get("text") or "") if isinstance(d, dict) else str(d)
            except json.JSONDecodeError:
                return r.text

        return self._patiently(call, self._adapt)

    def _adapt(self, text: str) -> bool:
        if "language" in text and self.language:
            self.language = "languages[]" if self.language == "language" and "languages" in text else \
                "language" if self.language == "languages[]" else ""
            return True
        if "format" in text and self.format:
            self.format = False
            return True
        return False


# ---------------------------------------------------------------- used by the setup window

_NOT_CHAT = re.compile(r"embed|whisper|transcribe|tts|speech|audio|image|dall-e|sora|video|moderation|realtime|rerank|guard", re.I)
_SPEECH = re.compile(r"whisper|transcribe|asr|speech-to-text|stt|voxtral|parakeet", re.I)


def list_models(s: Service) -> list[str]:
    """Models that suit the purpose (or all of them, if none look right)."""
    client = (chat_client(s) if s.purpose == "translate" else SpeechClient(s)).hurry()
    names = client.models()
    fits = [n for n in names if (_SPEECH.search(n) if s.purpose == "speech" else not _NOT_CHAT.search(n))]
    return fits or names


def test(s: Service) -> str:
    """Make one tiny real request. Returns what came back; raises ScribeError if it doesn't work."""
    if s.purpose == "translate":
        schema = {"type": "object", "properties": {"en": {"type": "string"}}, "required": ["en"]}
        client = chat_client(s).hurry()
        try:
            got = client.chat_json(s.model, "Translate the Japanese to English.", "おはようございます", schema,
                                   max_tokens=4000, think=False)
        except ValueError as e:
            raise ScribeError(f"{s.model} answered, but not in the format JPEN Scribe needs.",
                              "Try a larger or newer model, and check the address.") from e
        return str(got.get("en", ""))
    import numpy as np

    noise = np.random.default_rng(0).normal(0, 0.001, 16000).astype("float32")  # one second of near-silence
    SpeechClient(s).hurry().transcribe(noise, 16000)
    return ""
