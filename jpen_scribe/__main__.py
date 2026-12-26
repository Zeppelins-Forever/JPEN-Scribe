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


def run_headless(args) -> int:
    from . import config, hardware, media
    from .catalog import CONTENT_TYPES, CONTEXT_TOKENS, SPEECH_MODELS, TRANSLATOR_MODELS, recommended_translator
    from .llm import LMStudio
    from .errors import ScribeError
    from .usernotes import combine
    from .pipeline import JobSettings, output_paths, run_job

    cfg = config.load()
    try:
        notes = combine(args.notes, args.notes_file)  # first, so a bad file is reported before any slow work
        if not media.find_ffmpeg():
            print("ffmpeg not found; downloading a private copy...")
            media.download_ffmpeg()
        info = media.probe(Path(args.run))
        hw = hardware.detect()
        print(hw.summary())
        content = args.content or cfg.get("content", "general")
        sm_key = args.speech or CONTENT_TYPES[content].speech_model
        tr_key = args.translator or cfg.get("translator") or recommended_translator(hw.vram_total_gb)
        device, warn = hardware.speech_device(hw, SPEECH_MODELS[sm_key].vram_gb)
        if warn:
            print("Warning:", warn)
        lm = LMStudio(args.lmstudio or cfg.get("lmstudio_url", ""))
        up = lm.ping()
        found = lm.find(tr_key) if up else None
        if found and found.get("size_bytes"):
            size = found["size_bytes"] / hardware.GB
        else:
            size = TRANSLATOR_MODELS[tr_key].download_gb * 1e9 / hardware.GB if tr_key in TRANSLATOR_MODELS else 0
        est = lm.estimate_gb(tr_key, CONTEXT_TOKENS) if found else None
        fit = hardware.translator_fit(size, hw, est) if size else None
        if fit and fit.level == "none" and not args.yes:
            print(f"{tr_key} needs about {fit.need_gb:.0f} GB and won't fit in this PC's memory. Use --yes to try anyway.")
            return 2
        s = JobSettings(
            source=Path(args.run), audio_index=info.audio[args.track].index, content=content,
            speech_model=sm_key, translator=tr_key, notes=notes,
            review_notes=False, review_lines=False, honorifics=not args.no_honorifics, think=not args.no_think,
            make_mkv=not args.no_mkv, embed_video=args.embed, lmstudio_url=args.lmstudio or cfg.get("lmstudio_url", ""),
            speech_device=device, translator_gpu=fit.gpu if fit else "max", install_llmster=args.yes,
        )
        print(f"{info.describe()} · speech: {sm_key} · translator: {tr_key} ({fit.text if fit else 'size unknown'})")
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
    ap.add_argument("file", nargs="?", help="audio or video file to open in the app")
    ap.add_argument("--run", metavar="FILE", help="process FILE without the UI")
    ap.add_argument("--content", choices=["interview", "asmr", "stream", "general"])
    ap.add_argument("--speech", help="speech model key (see catalog.py)")
    ap.add_argument("--translator", help="LM Studio model key, e.g. google/gemma-4-31b")
    ap.add_argument("--notes", metavar="TEXT", help="names/topic hints for the AI")
    ap.add_argument("--notes-file", metavar="FILE",
                    help="read those hints from a text, Markdown or HTML file (added after --notes if you use both)")
    ap.add_argument("--track", type=int, default=0, help="audio track number (0 = first)")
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
