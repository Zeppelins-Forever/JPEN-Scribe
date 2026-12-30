"""Entry point.

    jpen-scribe                 open the app
    jpen-scribe FILE            open the app with FILE selected
    jpen-scribe --run FILE ...  no UI: process FILE with the given/remembered choices (good for batches)
    jpen-scribe --check         print what JPEN Scribe can see on this computer
"""

import argparse
import logging
import re
import os
import sys
from pathlib import Path

# Keep library progress bars and chatter out of the terminal UI.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

from platformdirs import user_log_dir  # noqa: E402

LOG_FILE = Path(user_log_dir("jpen-scribe", appauthor=False)) / "jpen-scribe.log"


def setup_logging() -> None:
    import warnings

    warnings.filterwarnings("ignore")
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=LOG_FILE, level=logging.INFO, encoding="utf-8",
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


class ConsoleUI:
    """Plain-terminal progress for --run."""

    def __init__(self, auto_yes: bool, show_ai: bool = False):
        self.auto_yes = auto_yes
        self.show_ai = show_ai
        self._ai_kind = ""
        self._last = ("", -1.0)

    def stage(self, key, state):
        from .pipeline import STAGES

        print(f"\n[{state:>7}] {dict(STAGES)[key]}", flush=True)

    def progress(self, frac, text):
        if not text:
            return
        base = re.sub(r"[\d.]+", "#", text.split("·")[0])
        f = frac if frac is not None else -1.0
        if base != self._last[0] or f >= 1.0 or f - self._last[1] >= 0.1:
            print(f"  {text}" + (f" ({frac:.0%})" if frac is not None else ""), flush=True)
            self._last = (base, f)

    def log(self, text):
        print(f"  · {text}", flush=True)

    def warn(self, text):
        self.warning = text
        self.log("Note: " + text)

    def review_notes(self, notes):
        print("\n----- AI notes -----\n" + notes + "--------------------", flush=True)
        return notes

    def review_lines(self, lines):
        for ln in lines[:15]:
            print(f"  {ln.start:7.2f} {ln.flag or ' '} {ln.ja}\n            {ln.en}")
        if len(lines) > 15:
            print(f"  ... {len(lines) - 15} more")
        return True

    def cancelled(self):
        return False

    def ai(self, kind, text):
        if not self.show_ai:
            return
        if kind in ("section", "note"):
            sys.stdout.write(f"\n  [{text}]\n")
            self._ai_kind = ""
        elif kind == "end":
            sys.stdout.write("\n")
            self._ai_kind = ""
        else:
            if kind != self._ai_kind:
                sys.stdout.write(f"\n  -- {kind} --\n")
                self._ai_kind = kind
            sys.stdout.write(text)
        sys.stdout.flush()


class ConsoleBatchUI(ConsoleUI):
    """--run with a folder."""

    def __init__(self, items, auto_yes: bool, show_ai: bool = False):
        super().__init__(auto_yes, show_ai)
        self.items = items
        self.states = ["in queue"] * len(items)

    def file_state(self, n, state, note=""):
        self.states[n] = state
        if state == "in progress":
            print(f"\n===== {n + 1} of {len(self.items)}: {self.items[n].rel}", flush=True)
        else:
            print(f"\n----- {state}: {self.items[n].rel}" + (f" ({note})" if note else ""), flush=True)

    def stop_after_file(self):
        return False


def run_headless(args) -> int:
    from dataclasses import replace

    from . import batch, config, hardware, media, services
    from .catalog import (ALIGNER_VRAM_GB, CONTENT_TYPES, CONTEXT_TOKENS, TRANSLATOR_MODELS,
                          recommended_translator)
    from .llm import LMStudio
    from .errors import ScribeError
    from .usernotes import combine
    from .pipeline import JobSettings, run_job

    cfg = config.load()

    def service(purpose: str, chosen: str) -> services.Service | None:
        if chosen != services.SERVICE:
            return None
        s = services.load(cfg, purpose)
        if not s:
            raise ScribeError("No AI service is set up for this yet.",
                              "Start the app once and choose 'Use an online or other AI service' in the model menu.")
        services.test(s)  # a wrong key should come up now, not after minutes of other work
        return s

    try:
        notes = combine(args.notes, args.notes_file)  # first, so a bad file is reported before any slow work
        if not media.find_ffmpeg():
            print("ffmpeg not found; downloading a private copy...")
            media.download_ffmpeg()
        source = Path(args.run).absolute()
        items = []
        if source.is_dir():
            found = batch.scan(source, args.recursive)
            items = found.todo(not args.redo)
            for rel, why in found.skipped:
                print(f"Skipping {rel}: {why}")
            print(f"{len(items)} files to process, {len(found.items) - len(items)} already have English subtitles.")
            if not items:
                return 0
        info = items[0].info if items else media.probe(source)
        hw = hardware.detect()
        print(hw.summary())
        content = args.content or cfg.get("content", "general")
        sm_key = args.speech or (services.SERVICE if cfg.get("speech") == services.SERVICE
                                 else CONTENT_TYPES[content].speech_model)
        tr_key = args.translator or cfg.get("translator") or recommended_translator(hw.vram_total_gb)
        notes_dir = Path(args.save_notes).expanduser().absolute() if args.save_notes else None

        def notes_file(path: Path) -> Path | None:
            return None if args.save_notes is None else batch.notes_path(path, notes_dir, source if items else None)

        s = JobSettings(
            source=info.path, audio_index=info.default_track.index if args.track is None else info.audio[args.track].index,
            content=content, speech_model=sm_key, translator=tr_key, notes=notes,
            review_notes=False, review_lines=False, honorifics=not args.no_honorifics, think=not args.no_think,
            make_mkv=not args.no_mkv, embed_video=args.embed, lmstudio_url=args.lmstudio or cfg.get("lmstudio_url", ""),
            install_llmster=args.yes, speech_service=service("speech", sm_key),
            translate_service=service("translate", tr_key), notes_file=notes_file(info.path),
        )
        s.speech_device, warn = hardware.speech_device(hw, max(s.speech.vram_gb, ALIGNER_VRAM_GB))
        if warn and not s.speech_service:
            print("Warning:", warn)
        fit = None
        if not s.translate_service:
            lm = LMStudio(s.lmstudio_url)
            found_model = lm.find(tr_key) if lm.ping() else None
            if found_model and found_model.get("size_bytes"):
                size = found_model["size_bytes"] / hardware.GB
            else:
                size = TRANSLATOR_MODELS[tr_key].download_gb * 1e9 / hardware.GB if tr_key in TRANSLATOR_MODELS else 0
            est = lm.estimate_gb(tr_key, CONTEXT_TOKENS) if found_model else None
            fit = hardware.translator_fit(size, hw, est) if size else None
            if fit and fit.level == "none" and not args.yes:
                print(f"{tr_key} needs about {fit.need_gb:.0f} GB and won't fit in this PC's memory. "
                      "Use --yes to try anyway.")
                return 2
            s.translator_gpu = fit.gpu if fit else "max"
        print(f"{'' if items else info.describe() + ' · '}speech: {s.speech.label} · translator: {s.translator_name}"
              + (f" ({fit.text})" if fit else ""))
        if items:
            ui = ConsoleBatchUI(items, args.yes, args.show_ai)
            try:
                batch.run_batch(items, lambda i: replace(s, source=i.info.path, audio_index=i.info.default_track.index,
                                                         notes_file=notes_file(i.info.path)), ui)
            finally:
                print("\n" + " · ".join(f"{ui.states.count(x)} {x}" for x in dict.fromkeys(ui.states)))
            return 1 if "failed" in ui.states else 0
        outs = run_job(s, info, ConsoleUI(args.yes, args.show_ai))
        print("\nDone:\n" + "\n".join(f"  {p}" for p in outs))
        return 0
    except ScribeError as e:
        print(f"\nError: {e.message}\n{e.hint}", file=sys.stderr)
        return 1


def check() -> int:
    from . import hardware, media
    from .llm import LMStudio, find_lms

    print("Python", sys.version.split()[0], "on", sys.platform)
    print("ffmpeg:", media.find_ffmpeg() or "not found")
    hw = hardware.detect()
    print(hw.summary())
    lm = LMStudio()
    print("LM Studio:", lm.status(), "| lms:", find_lms() or "not found")
    if lm.ping():
        for m in lm.models():
            print("  -", m.get("key"), f"{(m.get('size_bytes') or 0) / 1e9:.1f} GB",
                  "(loaded)" if m.get("loaded_instances") else "")
    print("Log file:", LOG_FILE)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(prog="jpen-scribe", description="Japanese audio/video -> JA + EN subtitles, locally.")
    ap.add_argument("file", nargs="?", help="audio or video file (or a folder of them) to open in the app")
    ap.add_argument("--run", metavar="FILE", help="process FILE, or every audio and video file in a folder, without the UI")
    ap.add_argument("--recursive", action="store_true", help="--run with a folder: also look in the folders inside it")
    ap.add_argument("--redo", action="store_true",
                    help="--run with a folder: also redo files that already have English subtitles")
    ap.add_argument("--content", choices=["interview", "asmr", "stream", "general"])
    ap.add_argument("--speech", help="speech model key (see catalog.py), or 'service' for the AI service set up in the app")
    ap.add_argument("--translator", help="LM Studio model key, e.g. google/gemma-4-31b, or 'service'")
    ap.add_argument("--notes", metavar="TEXT", help="names/topic hints for the AI")
    ap.add_argument("--notes-file", metavar="FILE",
                    help="read those hints from a text, Markdown or HTML file (added after --notes if you use both)")
    ap.add_argument("--save-notes", metavar="FOLDER", nargs="?", const="",
                    help="also save the AI's notes as a text file, next to the file or in FOLDER")
    ap.add_argument("--track", type=int, help="audio track number (0 = first; default: the Japanese one, if labelled)")
    ap.add_argument("--no-honorifics", action="store_true")
    ap.add_argument("--no-think", action="store_true", help="translator answers without reasoning first (3-5x faster)")
    ap.add_argument("--no-mkv", action="store_true", help="audio files: don't build the MKV")
    ap.add_argument("--embed", action="store_true", help="video files: also save a copy with subtitles embedded")
    ap.add_argument("--lmstudio", help="LM Studio address (default http://localhost:1234)")
    ap.add_argument("--yes", action="store_true", help="--run: agree to installs/downloads and memory warnings")
    ap.add_argument("--show-ai", action="store_true", help="--run: print the models' output (and thinking) live")
    ap.add_argument("--check", action="store_true", help="show detected hardware, ffmpeg and LM Studio")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):  # Japanese text must never crash a piped/legacy console
        try:
            stream.reconfigure(errors="replace", **({} if stream.isatty() else {"encoding": "utf-8"}))
        except (AttributeError, ValueError):
            pass
    setup_logging()
    if args.check:
        sys.exit(check())
    if args.run:
        sys.exit(run_headless(args))
    from .app import ScribeApp

    ScribeApp(Path(args.file) if args.file else None, args.notes or "", args.notes_file or "").run()


if __name__ == "__main__":
    main()
