"""Speech detection, transcription and word timing (all local, via PyTorch)."""

import fnmatch
import gc
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .catalog import ALIGNER_REPO, ContentType, SpeechModel
from .errors import Cancelled, ScribeError

log = logging.getLogger(__name__)
SR = 16000
Token = tuple[str, float, float]  # text, start, end (seconds in the original file)
Progress = Callable[[float, str], None]

_ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.py", "*.jinja"]


def load_wav(path: Path) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32")
    if sr != SR:
        raise ScribeError(f"Internal audio file has the wrong sample rate ({sr}).", "Delete the job cache and retry.")
    return wav


# ---------------------------------------------------------------- model downloads

def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def ensure_model(repo: str, label: str, progress: Progress, cancelled: Callable[[], bool]) -> str:
    """Download a Hugging Face model once (with progress) and return its local folder."""
    from huggingface_hub import HfApi, constants, snapshot_download

    try:
        return snapshot_download(repo, allow_patterns=_ALLOW, local_files_only=True)
    except Exception:
        pass  # not downloaded yet
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        total = sum(s.size or 0 for s in info.siblings
                    if any(fnmatch.fnmatch(s.rfilename, p) for p in _ALLOW)) or 1
    except Exception as e:
        raise ScribeError(f"Couldn't reach Hugging Face to download {label}.",
                          f"Check your internet connection. ({type(e).__name__}: {e})") from e

    cache = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "blobs"
    result: dict = {}

    def worker():
        try:
            result["path"] = snapshot_download(repo, allow_patterns=_ALLOW)
        except Exception as e:  # reported below
            result["error"] = e

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    while th.is_alive():
        if cancelled():
            raise Cancelled()  # the download thread finishes in the background and is reused next time
        done = _dir_size(cache)
        progress(min(done / total, 0.99), f"Downloading {label} (first time only): "
                                          f"{done / 1e9:.1f} / {total / 1e9:.1f} GB")
        th.join(1.0)
    if "error" in result:
        e = result["error"]
        raise ScribeError(f"Downloading {label} failed.", f"{type(e).__name__}: {e}") from e
    return result["path"]


def free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            # cuBLAS keeps a small (~8 MB) workspace that can pin a multi-GB block of cached memory,
            # which would stop empty_cache from giving it back. Clear it first.
            clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if clear:
                clear()
            torch.cuda.empty_cache()
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _dtype(device: str, half: str):
    import torch

    if device.startswith("cuda"):
        return getattr(torch, half)
    return torch.float32


def _oom_error(e: Exception, what: str) -> ScribeError:
    return ScribeError(f"Ran out of GPU memory while {what}.",
                       "Close other GPU-heavy programs (or unload models in LM Studio) and try again, "
                       "or pick a smaller speech model.") if "out of memory" in str(e).lower() else None


# ---------------------------------------------------------------- 1. find speech

def detect_speech(wav: np.ndarray, ct: ContentType, max_len: float, progress: Progress,
                  cancelled: Callable[[], bool]) -> list[tuple[float, float]]:
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    model = load_silero_vad()

    def cb(pct: float):
        if cancelled():
            raise Cancelled()
        progress(pct / 100, "Listening for speech")

    with torch.no_grad():
        ts = get_speech_timestamps(
            torch.from_numpy(wav), model, sampling_rate=SR, threshold=ct.vad_threshold,
            min_speech_duration_ms=ct.min_speech_ms, min_silence_duration_ms=ct.min_silence_ms,
            speech_pad_ms=60, max_speech_duration_s=max_len, return_seconds=True,
            progress_tracking_callback=cb,
        )
    return [(float(t["start"]), float(t["end"])) for t in ts]


def group_segments(regions: list[tuple[float, float]], max_len: float, duration: float,
                   join_gap: float = 1.0, pad: float = 0.25) -> list[tuple[float, float]]:
    """Join nearby speech into pieces of at most max_len seconds, cut only in pauses."""
    groups: list[list[float]] = []
    for s, e in regions:
        if groups and s - groups[-1][1] <= join_gap and e - groups[-1][0] <= max_len:
            groups[-1][1] = e
        else:
            groups.append([s, e])
    out = []
    for i, (s, e) in enumerate(groups):
        lo = (groups[i - 1][1] + s) / 2 if i else 0.0
        hi = (e + groups[i + 1][0]) / 2 if i + 1 < len(groups) else duration
        out.append((round(max(lo, s - pad), 3), round(min(hi, e + pad), 3)))
    return out


def _cut(wav: np.ndarray, seg: tuple[float, float]) -> np.ndarray:
    return wav[int(seg[0] * SR):int(seg[1] * SR)]


_REPEAT = re.compile(r"(.{1,20}?)\1{7,}")


def clean_text(text: str) -> str:
    """Tidy model output; collapse runaway repetition (a common failure on unclear audio)."""
    text = _REPEAT.sub(lambda m: m.group(1) * 3, text.strip())
    return re.sub(r"\s+", " ", text)


# ---------------------------------------------------------------- 2. transcribe

def transcribe(*args, **kwargs) -> list[str]:
    """Transcribe each piece. The model is loaded, used and released inside _transcribe; GPU memory is handed
    back only after that function has returned (until then its frame still holds the model)."""
    try:
        return _transcribe(*args, **kwargs)
    finally:
        free_memory()


def align(*args, **kwargs) -> list[list[Token] | None]:
    """Word-level timing for each piece (None where alignment failed). Releases the GPU afterwards."""
    try:
        return _align(*args, **kwargs)
    finally:
        free_memory()


def _transcribe(wav: np.ndarray, segments: list[tuple[float, float]], model: SpeechModel, device: str,
                notes: str, progress: Progress, cancelled: Callable[[], bool],
                on_text: Callable[[str], None] | None = None, client=None) -> list[str]:
    if not client:  # `client` is a services.SpeechClient when an online service does the listening
        path = ensure_model(model.repo, model.label, progress, cancelled)
    progress(0.0, f"Sending audio to {client.service.host}" if client else f"Loading {model.label}")
    texts: list[str] = []
    batch = 4
    try:
        if client:
            batch = client.parallel
            pool = ThreadPoolExecutor(batch)
            run = lambda auds: list(pool.map(lambda a: client.transcribe(a, SR), auds))
        elif model.backend == "qwen":
            from qwen_asr import Qwen3ASRModel

            asr = Qwen3ASRModel.from_pretrained(path, dtype=_dtype(device, "bfloat16"), device_map=device,
                                                max_inference_batch_size=batch, max_new_tokens=768)
            context = f"Background information: {notes}" if notes.strip() else ""
            run = lambda auds: [r.text for r in asr.transcribe(audio=[(a, SR) for a in auds],
                                                                language="Japanese", context=context)]
        elif model.backend == "whisper":
            from transformers import pipeline

            asr = pipeline("automatic-speech-recognition", model=path, device=device,
                           dtype=_dtype(device, "float16"))
            gen = {"language": "japanese", "task": "transcribe"}
            if "anime-whisper" in model.repo:  # settings its author recommends
                gen.update(no_repeat_ngram_size=0, repetition_penalty=1.0)
            run = lambda auds: [o["text"] for o in asr([{"raw": a, "sampling_rate": SR} for a in auds],
                                                        batch_size=batch, generate_kwargs=gen)]
        else:
            raise ScribeError(f"Unknown speech backend '{model.backend}' in catalog.")

        start = time.time()
        for i in range(0, len(segments), batch):
            if cancelled():
                raise Cancelled()
            new = [clean_text(t) for t in run([_cut(wav, s) for s in segments[i:i + batch]])]
            texts += new
            if on_text:
                for (a, _), t in zip(segments[i:i + batch], new):
                    on_text(f"[{int(a) // 60}:{int(a) % 60:02d}] {t}\n")
            done = min(i + batch, len(segments))
            eta = (time.time() - start) / done * (len(segments) - done)
            progress(done / len(segments), f"Transcribed {done}/{len(segments)} pieces · ~{_eta(eta)} left")
    except (Cancelled, ScribeError):
        raise
    except Exception as e:
        raise _oom_error(e, "transcribing") or e
    return texts


def _eta(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}m {sec % 60:02d}s" if sec >= 60 else f"{sec}s"


# ---------------------------------------------------------------- 3. align

def _align(wav: np.ndarray, segments: list[tuple[float, float]], texts: list[str], device: str,
           progress: Progress, cancelled: Callable[[], bool]) -> list[list[Token] | None]:
    path = ensure_model(ALIGNER_REPO, "the timing model", progress, cancelled)
    progress(0.0, "Loading the timing model")
    out: list[list[Token] | None] = [None] * len(segments)
    todo = [i for i, t in enumerate(texts) if t.strip()]
    batch = 8
    try:
        from qwen_asr import Qwen3ForcedAligner

        aligner = Qwen3ForcedAligner.from_pretrained(path, dtype=_dtype(device, "bfloat16"), device_map=device)

        def run(idx: list[int]):
            res = aligner.align(audio=[(_cut(wav, segments[i]), SR) for i in idx],
                                text=[texts[i] for i in idx], language=["Japanese"] * len(idx))
            for i, r in zip(idx, res):
                off = segments[i][0]
                out[i] = [(it.text, off + float(it.start_time), off + float(it.end_time)) for it in r]

        for n in range(0, len(todo), batch):
            if cancelled():
                raise Cancelled()
            chunk = todo[n:n + batch]
            try:
                run(chunk)
            except Exception as e:
                if "out of memory" in str(e).lower():
                    raise
                log.warning("Batch alignment failed (%s); retrying one by one", e)
                for i in chunk:
                    try:
                        run([i])
                    except Exception as e2:
                        log.warning("Alignment failed for piece %d: %s", i, e2)
            done = min(n + batch, len(todo))
            progress(done / max(1, len(todo)), f"Timed {done}/{len(todo)} pieces")
    except (Cancelled, ScribeError):
        raise
    except Exception as e:
        raise _oom_error(e, "aligning timing") or e
    return out
