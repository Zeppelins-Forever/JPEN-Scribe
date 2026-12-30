"""Talk to LM Studio (desktop app or the headless `llmster` daemon - they share the same API and `lms` CLI)."""

import json
import logging
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import httpx

from .catalog import CONTEXT_TOKENS
from .errors import Cancelled, ScribeError

log = logging.getLogger(__name__)
INSTANCE_ID = "jpen-scribe-translator"
DEFAULT_URL = "http://localhost:1234"
IS_WINDOWS = sys.platform == "win32"
StreamFn = Callable[[str, str], None]  # (kind, text): kind is "thinking", "answer" or "end"


def install_command() -> list[str]:
    if IS_WINDOWS:
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                "irm https://lmstudio.ai/install.ps1 | iex"]
    return ["bash", "-c", "curl -fsSL https://lmstudio.ai/install.sh | bash"]


def find_lms() -> str | None:
    found = shutil.which("lms")
    if found:
        return found
    exe = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if IS_WINDOWS else "lms")
    return str(exe) if exe.exists() else None


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    kw = {}
    if IS_WINDOWS:
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout, **kw)


_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\r")


def _tail(p: subprocess.CompletedProcess, n: int = 6) -> str:
    text = _ANSI.sub("\n", (p.stdout or "") + "\n" + (p.stderr or ""))
    return "\n".join([l for l in text.splitlines() if l.strip()][-n:])


# What a failed load looks like when the GPU is full. Depending on which part didn't fit, the engine either reports
# the failed allocation or simply crashes (SIGABRT on Linux).
_MEMORY_ERROR = re.compile(r"allocat|out of memory|SIGABRT|before becoming healthy", re.I)
_GPU_STEPS = (0.98, 0.95, 0.85, 0.7, 0.5)  # small steps first: every layer moved to RAM costs a lot of speed


def _less_gpu(gpu: str) -> str | None:
    """The next smaller `--gpu` value to try after running out of GPU memory, or None to give up."""
    if gpu == "off":
        return None
    now = 1.0 if gpu == "max" else float(gpu)
    return next((f"{step:.2f}" for step in _GPU_STEPS if step < now), None)


class Refused(ScribeError):
    """The server answered with an error status."""

    def __init__(self, r: httpx.Response):
        self.status, self.body = r.status_code, r.text
        try:
            self.retry_after = float(r.headers.get("retry-after", ""))
        except ValueError:
            self.retry_after = None
        super().__init__(f"LM Studio refused the request ({self.status}).", self.body[:500])


class ChatClient:
    """Asks a chat model for JSON answers and streams them. LMStudio and the online services build on this."""
    context = CONTEXT_TOKENS    # room for the prompt and the reply together
    max_reply = CONTEXT_TOKENS  # most tokens to ask for in one reply
    path = "/v1/chat/completions"

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.http = httpx.Client(timeout=httpx.Timeout(15.0, read=900.0))
        self.cancelled: Callable[[], bool] = lambda: False

    def chat_json(self, model_id: str, system: str, user: str, schema: dict, max_tokens: int = 4096,
                  temperature: float = 0.3, think: bool = True, stream: StreamFn | None = None) -> dict:
        """Ask for a JSON answer matching `schema`. Streams the reply so `stream(kind, text)` can show it live
        (kind is "thinking" or "answer"). Raises Truncated if the token budget ran out before the answer ended."""
        content, finish, usage, secs = self._complete(model_id, system, user, schema, max_tokens, temperature, think,
                                                      stream=stream)
        details = usage.get("completion_tokens_details") or {}
        log.info("chat: %.0fs, finish=%s, prompt=%s, output=%s (thinking %s), think=%s", secs, finish,
                 usage.get("prompt_tokens"), usage.get("completion_tokens"), details.get("reasoning_tokens"), think)
        if finish == "length":
            raise Truncated(f"ran out of tokens ({usage.get('completion_tokens')} used, "
                            f"{details.get('reasoning_tokens')} of them thinking)")
        return parse_json(content)

    def _complete(self, *request, stream: StreamFn | None) -> tuple[str, str, dict, float]:
        raise NotImplementedError

    def _stream(self, body: dict, stream: StreamFn | None) -> tuple[str, str, dict, float]:
        content, finish, usage, start = "", "", {}, time.time()
        with self.http.stream("POST", self.url + self.path, json=body) as r:
            if r.status_code >= 400:
                r.read()
                raise Refused(r)
            for line in r.iter_lines():
                if self.cancelled():
                    raise Cancelled()  # leaving the block closes the connection, which stops the model
                chunk = self._chunk(line)
                if not chunk:
                    continue
                if chunk.get("error"):
                    raise ScribeError("The AI reported an error.", json.dumps(chunk["error"], ensure_ascii=False)[:500])
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    thought = delta.get("reasoning_content") or delta.get("reasoning")
                    if thought and stream:
                        stream("thinking", thought)
                    if delta.get("content"):
                        content += delta["content"]
                        if stream:
                            stream("answer", delta["content"])
                    finish = choice.get("finish_reason") or finish
        if stream:
            stream("end", "")
        return content, finish, usage, time.time() - start

    def _chunk(self, line: str) -> dict | None:
        """One line of the reply stream as a dict, or None if it carries nothing."""
        data = line[5:].strip() if line.startswith("data:") else ""
        if not data or data == "[DONE]":
            return None
        try:
            return json.loads(data)
        except json.JSONDecodeError:
            return None


class LMStudio(ChatClient):
    def __init__(self, url: str = DEFAULT_URL):
        super().__init__(url or DEFAULT_URL)
        self._no_reasoning_cfg = False

    @property
    def is_local(self) -> bool:
        return (urlparse(self.url).hostname or "") in ("localhost", "127.0.0.1", "::1")

    # ------------------------------------------------------------ status / start / install
    def ping(self) -> bool:
        try:
            return self.http.get(f"{self.url}/api/v1/models", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def status(self) -> str:
        """'running', 'installed' (not running), 'missing', or 'unreachable' (remote server down)."""
        if self.ping():
            return "running"
        if not self.is_local:
            return "unreachable"
        return "installed" if find_lms() else "missing"

    def start(self, log_fn: Callable[[str], None] = log.info) -> None:
        lms = find_lms()
        if not lms:
            raise ScribeError("LM Studio / llmster isn't installed.")
        log_fn("Starting the LM Studio engine...")
        p = None
        try:
            p = _run([lms, "daemon", "up"], 120)  # llmster; harmless if the desktop app is used instead
            log.info("lms daemon up: %s", _tail(p))
            p = _run([lms, "server", "start"], 120)
            log.info("lms server start: %s", _tail(p))
        except subprocess.TimeoutExpired:
            pass
        for _ in range(60):
            if self.ping():
                log_fn("LM Studio is running.")
                return
            time.sleep(1)
        raise ScribeError("LM Studio didn't start.",
                          f"Try running `{lms} server start` in a terminal to see what's wrong.\n{_tail(p) if p else ''}")

    def install(self, log_fn: Callable[[str], None] = log.info) -> None:
        cmd = install_command()
        log_fn("Installing llmster (LM Studio's background engine)... this can take a few minutes.")
        try:
            p = _run(cmd, 1800)
        except FileNotFoundError as e:
            raise ScribeError("Couldn't run the llmster installer.",
                              f"{e}. You can install LM Studio manually from https://lmstudio.ai") from e
        except subprocess.TimeoutExpired as e:
            raise ScribeError("The llmster installer took too long.", "Check your internet connection.") from e
        log.info("installer output:\n%s", _tail(p, 40))
        if p.returncode != 0 or not find_lms():
            raise ScribeError("Installing llmster failed.",
                              f"{_tail(p)}\nYou can install LM Studio manually from https://lmstudio.ai")
        log_fn("llmster installed.")

    # ------------------------------------------------------------ models
    def _get(self, path: str) -> dict:
        try:
            r = self.http.get(self.url + path)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as e:
            raise self._http_error(e) from e

    def _post(self, path: str, body: dict, timeout: float | None = None) -> dict:
        try:
            r = self.http.post(self.url + path, json=body, timeout=timeout or httpx.USE_CLIENT_DEFAULT)
            if r.status_code >= 400:
                raise ScribeError(f"LM Studio refused the request ({r.status_code}).", r.text[:500])
            return r.json()
        except httpx.HTTPError as e:
            raise self._http_error(e) from e

    def _http_error(self, e: Exception) -> ScribeError:
        if isinstance(e, httpx.ConnectError):
            return ScribeError(f"Can't connect to LM Studio at {self.url}.",
                               "Is it still running? Restart it, or check the address in Advanced settings.")
        if isinstance(e, httpx.TimeoutException):
            return ScribeError("LM Studio took too long to answer.",
                               "The model may be running mostly from RAM; try a smaller model.")
        return ScribeError(f"Problem talking to LM Studio: {e}")

    def models(self) -> list[dict]:
        return [m for m in self._get("/api/v1/models").get("models", []) if m.get("type") == "llm"]

    def find(self, key: str) -> dict | None:
        key = key.lower()
        for m in self.models():
            k = str(m.get("key", "")).lower()
            if k == key or k.startswith(key + "@") or k.endswith("/" + key.split("/")[-1]):
                return m
        return None

    def download(self, key: str, progress: Callable[[float, str], None], cancelled: Callable[[], bool]) -> None:
        r = self._post("/api/v1/models/download", {"model": key})
        if r.get("status") == "already_downloaded":
            return
        job = r.get("job_id")
        if not job:
            raise ScribeError(f"LM Studio couldn't start downloading {key}.", json.dumps(r)[:300])
        while True:
            if cancelled():
                raise Cancelled()  # the download keeps going inside LM Studio and is reused next time
            st = self._get(f"/api/v1/models/download/status/{job}")
            status = st.get("status")
            if status == "completed":
                return
            if status == "failed":
                raise ScribeError(f"Downloading {key} failed.", "Check your internet connection and disk space.")
            total = st.get("total_size_bytes") or r.get("total_size_bytes") or 0
            done = st.get("downloaded_bytes") or 0
            speed = (st.get("bytes_per_second") or 0) / 1e6
            frac = done / total if total else 0.0
            progress(frac, f"Downloading {key}: {done / 1e9:.1f} / {total / 1e9:.1f} GB ({speed:.0f} MB/s)"
                     + (" — paused in LM Studio" if status == "paused" else ""))
            time.sleep(1.5)

    def estimate_gb(self, key: str, context: int) -> float | None:
        """LM Studio's own estimate of the memory needed to load `key` fully on the GPU (GiB), or None."""
        lms = find_lms()
        if not (self.is_local and lms):
            return None
        try:
            p = _run([lms, "load", key, "--context-length", str(context), "--gpu", "max", "--estimate-only"], 60)
        except (subprocess.TimeoutExpired, OSError):
            return None
        m = re.search(r"Estimated Total Memory:\s*([\d.]+)\s*GiB", _ANSI.sub("", p.stdout + p.stderr))
        return float(m.group(1)) if m else None

    def is_loaded(self, instance_id: str = INSTANCE_ID) -> bool:
        try:
            models = self._get("/api/v1/models").get("models", [])
        except ScribeError:
            return False
        return any(i.get("id") == instance_id for m in models for i in (m.get("loaded_instances") or []))

    def unload(self, instance_id: str = INSTANCE_ID) -> None:
        """Free the translator's memory. Quiet no-op if it isn't loaded."""
        if not self.is_loaded(instance_id):
            return
        try:
            self.http.post(f"{self.url}/api/v1/models/unload", json={"instance_id": instance_id}, timeout=120)
            log.info("unloaded %s", instance_id)
        except httpx.HTTPError as e:
            log.warning("couldn't unload %s: %s", instance_id, e)

    def load(self, key: str, context: int, gpu: str, log_fn: Callable[[str], None] = log.info) -> str:
        """Load the model under our own identifier. `gpu` is 'max', 'off' or a 0-1 ratio."""
        self.unload()  # a leftover instance from an earlier run that didn't finish cleanly
        lms = find_lms()
        if self.is_local and lms:
            while True:
                # --parallel 1: we send one request at a time. LM Studio's default (4 slots) reserves about 2 GB more
                # for Gemma 4 31B, which its own estimate doesn't count, so the model no longer fits on a 24 GB GPU.
                # --ttl: if JPEN Scribe is killed mid-job, LM Studio frees the memory by itself after an idle hour.
                cmd = [lms, "load", key, "--context-length", str(context), "--parallel", "1", "--gpu", gpu,
                       "--identifier", INSTANCE_ID, "--ttl", "3600", "-y"]
                log.info("running: %s", " ".join(cmd))
                try:
                    p = _run(cmd, 1800)
                except subprocess.TimeoutExpired as e:
                    raise ScribeError("Loading the translation model took more than 30 minutes.") from e
                if p.returncode == 0:
                    return INSTANCE_ID
                error = _tail(p)
                less = _less_gpu(gpu) if _MEMORY_ERROR.search(error) else None
                if less is None:
                    raise ScribeError(f"LM Studio couldn't load {key}.", error +
                                      "\nIt may not fit in memory; try a smaller model.")
                log.warning("load failed with --gpu %s, retrying with %s:\n%s", gpu, less, error)
                log_fn(f"Not enough free GPU memory. Trying again with about {float(less):.0%} of the model on the GPU "
                       "and the rest in RAM; translating will be slower.")
                gpu = less
        # remote server: let LM Studio decide GPU offload itself
        self._post("/api/v1/models/load", {"model": key, "context_length": context, "parallel": 1}, timeout=1800)
        return self._loaded_id(key)

    def _loaded_id(self, key: str) -> str:
        m = self.find(key)
        inst = (m or {}).get("loaded_instances") or []
        if not inst:
            raise ScribeError(f"{key} was loaded but LM Studio doesn't list it.")
        return inst[0]["id"]

    # ------------------------------------------------------------ chat
    def _complete(self, model_id, system, user, schema, max_tokens, temperature, think, stream=None):
        body = {
            "model": model_id,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "result", "strict": True, "schema": schema}},
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not think and not self._no_reasoning_cfg:
            body["reasoning_effort"] = "none"  # skip the model's private "thinking" (much faster)
        try:
            return self._stream(body, stream)
        except httpx.HTTPError as e:
            raise self._http_error(e) from e
        except ScribeError as e:
            if "reasoning" not in str(e).lower() or "reasoning_effort" not in body:
                raise
            self._no_reasoning_cfg = True  # this model can't switch thinking off; ask normally
            body.pop("reasoning_effort")
            try:
                return self._stream(body, stream)
            except httpx.HTTPError as e2:
                raise self._http_error(e2) from e2


class Truncated(ValueError):
    """The model hit its token limit (usually from thinking too long) before finishing its answer."""


def parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a >= 0 and b > a:
            try:
                return json.loads(text[a:b + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError("model did not return valid JSON: " + text[:200])
