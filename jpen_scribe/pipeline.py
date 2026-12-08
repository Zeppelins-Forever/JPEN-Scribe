"""Runs the whole job, step by step. Each step's result is cached so a re-run (or a crash) resumes cheaply."""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from platformdirs import user_cache_dir

from . import media, speech, subtitles, translate
from .catalog import CONTENT_TYPES, CONTEXT_TOKENS, SPEECH_MODELS
from .errors import Cancelled, ScribeError
from .llm import DEFAULT_URL, INSTANCE_ID, LMStudio
from .subtitles import Line

log = logging.getLogger(__name__)

STAGES = [
    ("prepare", "Prepare audio"),
    ("speech", "Find speech"),
    ("transcribe", "Transcribe Japanese"),
    ("align", "Align timing"),
    ("translator", "Start translator"),
    ("notes", "Read for context"),
    ("translate", "Translate to English"),
    ("review", "Review"),
    ("save", "Save files"),
]


@dataclass
class JobSettings:
    source: Path
    audio_index: int
    content: str
    speech_model: str
    translator: str
    notes: str = ""
    review_notes: bool = True
    review_lines: bool = True
    honorifics: bool = True
    think: bool = True
    make_mkv: bool = True
    embed_video: bool = False
    lmstudio_url: str = DEFAULT_URL
    speech_device: str = "cuda:0"
    translator_gpu: str = "max"
    install_llmster: bool = False


class JobUI(Protocol):
    def stage(self, key: str, state: str) -> None: ...          # running / done / skipped
    def progress(self, frac: float | None, text: str) -> None: ...
    def log(self, text: str) -> None: ...
    def review_notes(self, notes: str) -> str | None: ...       # edited notes, or None to cancel
    def review_lines(self, lines: list[Line]) -> bool: ...      # False to cancel
    def cancelled(self) -> bool: ...
    def ai(self, kind: str, text: str) -> None: ...                # live model output: thinking/answer/note/...


def output_paths(s: JobSettings, info: media.MediaInfo) -> dict[str, Path]:
    base = s.source.with_suffix("")
    out = {"ja": Path(f"{base}.ja.srt"), "en": Path(f"{base}.en.srt")}
    if info.has_video and s.embed_video:
        out["video"] = Path(f"{base}.subbed.mkv")
    elif not info.has_video and s.make_mkv:
        out["mkv"] = Path(f"{base}.subbed.mkv") if s.source.suffix.lower() == ".mkv" else s.source.with_suffix(".mkv")
    return out


def _h(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:10]


def job_dir(s: JobSettings) -> Path:
    st = s.source.stat()
    d = Path(user_cache_dir("jpen-scribe", appauthor=False)) / "jobs" / _h(s.source.resolve(), st.st_size,
                                                                         st.st_mtime_ns, s.audio_index)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def _save(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run_job(s: JobSettings, info: media.MediaInfo, ui: JobUI) -> list[Path]:
    ct = CONTENT_TYPES[s.content]
    sm = SPEECH_MODELS[s.speech_model]
    work = job_dir(s)
    log.info("job folder: %s", work)
    ui.log(f"Working folder: {work}")
    lm: LMStudio | None = None
    model_id = INSTANCE_ID
    ai = getattr(ui, "ai", None)  # optional live view of what the models are producing

    def step(key):
        if ui.cancelled():
            raise Cancelled()
        ui.stage(key, "running")
        ui.progress(None, "")

    try:
        # 1. audio ----------------------------------------------------------------
        step("prepare")
        wav_path = work / "audio.wav"
        if not wav_path.exists():
            media.extract_audio(info, s.audio_index, wav_path,
                                lambda f: ui.progress(f, "Decoding audio"), ui.cancelled)
        wav = speech.load_wav(wav_path)
        cover = None
        if "mkv" in output_paths(s, info):
            cover = work / "cover.png"
            if not cover.exists() and not media.extract_cover(info, cover):
                cover = None
        ui.stage("prepare", "done")

        # 2. speech regions ------------------------------------------------------
        step("speech")
        seg_file = work / f"segments-{_h(ct.key, sm.max_segment_s)}.json"
        segments = _load(seg_file)
        if segments is None:
            regions = speech.detect_speech(wav, ct, sm.max_segment_s, ui.progress, ui.cancelled)
            segments = speech.group_segments(regions, sm.max_segment_s, info.duration)
            _save(seg_file, segments)
        segments = [tuple(x) for x in segments]
        if not segments:
            raise ScribeError("No speech was found in this audio.",
                              "If it's very quiet or whispered, choose 'ASMR / drama / roleplay'.")
        talk = sum(e - s_ for s_, e in segments)
        ui.log(f"Found {len(segments)} pieces of speech ({media.fmt_duration(talk)} of talking).")
        ui.stage("speech", "done")

        # 3. transcription ---------------------------------------------------------
        step("transcribe")
        tr_file = work / f"transcript-{sm.key}-{_h(seg_file.name, s.notes)}.json"
        texts = _load(tr_file)
        if texts is None:
            if ai:
                ai("section", f"{sm.label}: transcript")
            texts = speech.transcribe(wav, segments, sm, s.speech_device, s.notes, ui.progress, ui.cancelled,
                                      (lambda t: ai("answer", t)) if ai else None)
            _save(tr_file, texts)
        if not any(t.strip() for t in texts):
            raise ScribeError("The speech model didn't hear any words.",
                              "Try a different speech model or content type.")
        ui.stage("transcribe", "done")

        # 4. timing ---------------------------------------------------------------
        step("align")
        al_file = work / f"aligned-{tr_file.stem}.json"
        aligned = _load(al_file)
        if aligned is None:
            aligned = speech.align(wav, segments, texts, s.speech_device, ui.progress, ui.cancelled)
            _save(al_file, aligned)
        del wav
        lines = subtitles.build_lines(segments, texts, aligned)
        missing = sum(1 for t, a in zip(texts, aligned) if t.strip() and not a)
        if missing:
            ui.log(f"Note: precise timing failed for {missing} piece(s); their timing is estimated.")
        ui.log(f"Made {len(lines)} subtitle lines.")
        ui.stage("align", "done")

        # 5. translator -------------------------------------------------------------
        step("translator")
        lm = LMStudio(s.lmstudio_url)
        if s.install_llmster and lm.status() == "missing":
            lm.install(ui.log)
        status = lm.status()
        if status == "installed":
            lm.start(ui.log)
        elif status == "missing":
            raise ScribeError("LM Studio / llmster isn't installed.", "Restart and allow JPEN Scribe to install it.")
        elif status == "unreachable":
            raise ScribeError(f"Can't reach LM Studio at {lm.url}.",
                              "Make sure it's running there with its server enabled.")
        if not lm.find(s.translator):
            if not lm.is_local:
                raise ScribeError(f"{s.translator} isn't downloaded on the LM Studio at {lm.url}.",
                                  "Download it there first, or pick a model it already has.")
            ui.log(f"Downloading {s.translator}...")
            lm.download(s.translator, ui.progress, ui.cancelled)
        ui.progress(None, f"Loading {s.translator} (this can take a minute)...")
        model_id = lm.load(s.translator, CONTEXT_TOKENS, s.translator_gpu, ui.log)
        ui.log(f"Translator ready: {s.translator}")
        ui.stage("translator", "done")

        # 6. context notes ----------------------------------------------------------
        step("notes")
        transcript_hash = _h(*[ln.ja for ln in lines])
        notes_file = work / f"notes-{_h(s.translator, transcript_hash, s.notes, ct.key)}.txt"
        if notes_file.exists():
            notes = notes_file.read_text(encoding="utf-8")
        else:
            if ai:
                ai("section", f"{s.translator}: reading for context")
            notes = translate.build_context(lm, model_id, lines, ct, s.notes, ui.progress, ui.cancelled, ai)
            notes_file.write_text(notes, encoding="utf-8")
        if s.review_notes:
            ui.progress(None, "Waiting for you to check the notes...")
            edited = ui.review_notes(notes)
            if edited is None:
                raise Cancelled()
            notes = edited
            notes_file.write_text(notes, encoding="utf-8")
        ui.stage("notes", "done")

        # 7. translation ------------------------------------------------------------
        step("translate")
        if not lm.is_loaded(model_id):  # e.g. LM Studio unloaded it while the notes were being reviewed
            ui.log("The translator was unloaded while waiting; loading it again...")
            model_id = lm.load(s.translator, CONTEXT_TOKENS, s.translator_gpu, ui.log)
        if ai:
            ai("section", f"{s.translator}: translating")
        ui.progress(0.0, "Translating the first batch...")
        done_file = work / f"translation-{_h(s.translator, transcript_hash, notes, s.honorifics, ct.key)}.json"
        done = _load(done_file) or {}
        if done:
            ui.log(f"Resuming: {len(done)} lines were already translated.")
        translate.translate_lines(lm, model_id, lines, ct, notes, s.honorifics, done,
                                  lambda: _save(done_file, done), ui.progress, ui.cancelled, s.think, ai)
        bad = sum(1 for ln in lines if ln.flag == "!")
        if bad:
            ui.log(f"Warning: {bad} line(s) couldn't be translated; they're marked with ! in the review.")
        lm.unload(model_id)  # free the GPU before the review screen and saving
        ui.stage("translate", "done")

        # 8. review --------------------------------------------------------------------
        if s.review_lines:
            step("review")
            ui.progress(None, "Waiting for your review...")
            if not ui.review_lines(lines):
                raise Cancelled()
            ui.stage("review", "done")
        else:
            ui.stage("review", "skipped")

        # 9. save ------------------------------------------------------------------------
        step("save")
        final = subtitles.polish_timing(lines, info.duration)
        _save(work / "final-lines.json", [ln.to_dict() for ln in final])
        out = output_paths(s, info)
        subtitles.write_srt(final, out["ja"], "ja")
        subtitles.write_srt(final, out["en"], "en")
        if "mkv" in out:
            media.make_audio_mkv(info, s.audio_index, cover, out["en"], out["ja"], out["mkv"],
                                 lambda f: ui.progress(f, "Building MKV"), ui.cancelled)
        if "video" in out:
            media.embed_into_video(info, out["en"], out["ja"], out["video"],
                                   lambda f: ui.progress(f, "Embedding subtitles"), ui.cancelled)
        wav_path.unlink(missing_ok=True)  # big; everything else in the job folder is small
        ui.stage("save", "done")
        return list(out.values())
    finally:
        if lm is not None:
            lm.unload(model_id)
