"""Runs the whole job, step by step. Each step's result is cached so a re-run (or a crash) resumes cheaply."""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from platformdirs import user_cache_dir

from . import media, services, speech, subtitles, translate
from .catalog import CONTENT_TYPES, CONTEXT_TOKENS, SPEECH_MODELS, SpeechModel
from .errors import Cancelled, NoSpeech, ScribeError
from .llm import DEFAULT_URL, INSTANCE_ID, ChatClient, LMStudio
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
    speech_service: services.Service | None = None     # used instead of speech_model
    translate_service: services.Service | None = None  # used instead of translator
    notes_file: Path | None = None  # also save the AI's notes here

    @property
    def speech(self) -> SpeechModel:
        if s := self.speech_service:
            return SpeechModel(f"service-{_h(s.url, s.model)}", s.name, "", "service", 0, 0, 28, "")
        return SPEECH_MODELS[self.speech_model]

    @property
    def translator_name(self) -> str:
        return self.translate_service.name if self.translate_service else self.translator


class JobUI(Protocol):
    def stage(self, key: str, state: str) -> None: ...          # running / done / skipped
    def progress(self, frac: float | None, text: str) -> None: ...
    def log(self, text: str) -> None: ...
    def warn(self, text: str) -> None: ...                         # finished, but the user should know about this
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
    if s.notes_file:
        out["notes"] = s.notes_file
    return out


def save_text(path: Path, text: str) -> None:
    """Write a file for the user, making its folder if needed."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.rstrip() + "\n", encoding="utf-8")
    except OSError as e:
        raise ScribeError(f"Couldn't save {path.name}.", str(e)) from e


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


def _load_translator(s: JobSettings, lm: LMStudio, ui: JobUI) -> str:
    """Get LM Studio going with the chosen model, installing and downloading as needed. Returns the id to use."""
    if s.install_llmster and lm.status() == "missing":
        lm.install(ui.log)
    status = lm.status()
    if status == "installed":
        lm.start(ui.log)
    elif status == "missing":
        raise ScribeError("LM Studio / llmster isn't installed.", "Restart and allow JPEN Scribe to install it.",
                          fatal=True)
    elif status == "unreachable":
        raise ScribeError(f"Can't reach LM Studio at {lm.url}.", "Make sure it's running there with its server enabled.",
                          fatal=True)
    if not lm.find(s.translator):
        if not lm.is_local:
            raise ScribeError(f"{s.translator} isn't downloaded on the LM Studio at {lm.url}.",
                              "Download it there first, or pick a model it already has.", fatal=True)
        ui.log(f"Downloading {s.translator}...")
        lm.download(s.translator, ui.progress, ui.cancelled)
    ui.progress(None, f"Loading {s.translator} (this can take a minute)...")
    model_id = lm.load(s.translator, CONTEXT_TOKENS, s.translator_gpu, ui.log)
    ui.log(f"Translator ready: {s.translator}")
    return model_id


def run_job(s: JobSettings, info: media.MediaInfo, ui: JobUI) -> list[Path]:
    ct = CONTENT_TYPES[s.content]
    sm = s.speech
    work = job_dir(s)
    log.info("job folder: %s", work)
    ui.log(f"Working folder: {work}")
    lm: ChatClient | None = None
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
            raise NoSpeech("No speech was found in this audio.",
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
                                      (lambda t: ai("answer", t)) if ai else None,
                                      services.SpeechClient(s.speech_service, ui.cancelled) if s.speech_service else None)
            _save(tr_file, texts)
        if not any(t.strip() for t in texts):
            raise NoSpeech("The speech model didn't hear any words.",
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
        if not lines:
            raise NoSpeech("The speech model didn't hear any words.", "It only heard sounds, such as breathing.")
        ui.log(f"Made {len(lines)} subtitle lines.")
        ui.stage("align", "done")

        # 5. translator -------------------------------------------------------------
        step("translator")
        if s.translate_service:
            lm, model_id = services.chat_client(s.translate_service), s.translate_service.model
            ui.log(f"Translating with {s.translator_name}")
        else:
            lm = LMStudio(s.lmstudio_url)
            model_id = _load_translator(s, lm, ui)
        lm.cancelled = ui.cancelled
        ui.stage("translator", "done")

        # 6. context notes ----------------------------------------------------------
        step("notes")
        transcript_hash = _h(*[ln.ja for ln in lines])
        file_name = " ".join(s.source.stem.split())  # one line, whatever the name contains
        notes_file = work / f"notes-{_h(s.translator_name, transcript_hash, s.notes, ct.key, file_name)}.txt"
        if notes_file.exists():
            notes = notes_file.read_text(encoding="utf-8")
        else:
            if ai:
                ai("section", f"{s.translator_name}: reading for context")
            notes = translate.build_context(lm, model_id, lines, ct, s.notes, file_name, ui.progress, ui.cancelled, ai)
            notes_file.write_text(notes, encoding="utf-8")
        if s.review_notes:
            ui.progress(None, "Waiting for you to check the notes...")
            edited = ui.review_notes(notes)
            if edited is None:
                raise Cancelled()
            notes = edited
            notes_file.write_text(notes, encoding="utf-8")
        if s.notes_file:  # now rather than at the end, so they're there even if the translation is interrupted
            save_text(s.notes_file, notes)
            ui.log(f"Saved the AI's notes: {s.notes_file}")
        ui.stage("notes", "done")

        # 7. translation ------------------------------------------------------------
        step("translate")
        if not lm.is_loaded(model_id):  # e.g. LM Studio unloaded it while the notes were being reviewed
            ui.log("The translator was unloaded while waiting; loading it again...")
            model_id = lm.load(s.translator, CONTEXT_TOKENS, s.translator_gpu, ui.log)
        if ai:
            ai("section", f"{s.translator_name}: translating")
        ui.progress(0.0, "Translating the first batch...")
        done_file = work / f"translation-{_h(s.translator_name, transcript_hash, notes, s.honorifics, ct.key)}.json"
        done = _load(done_file) or {}
        if done:
            ui.log(f"Resuming: {len(done)} lines were already translated.")
        translate.translate_lines(lm, model_id, lines, ct, notes, s.honorifics, done,
                                  lambda: _save(done_file, done), ui.progress, ui.cancelled, s.think, ai)
        bad = sum(1 for ln in lines if ln.flag == "!")
        if bad == len(lines):
            raise ScribeError(f"{s.translator_name} didn't translate any of it.",
                              "It may have refused the content, or be too small for this. Try another model.")
        if bad:
            ui.warn(f"{bad} of {len(lines)} lines couldn't be translated"
                    + ("; they're marked with ! in the review." if s.review_lines else ", so they have no English."))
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
