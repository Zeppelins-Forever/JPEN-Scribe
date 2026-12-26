"""The terminal UI (Textual)."""

import asyncio
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from rich.cells import cell_len
from textual.widgets import (Button, Checkbox, Collapsible, DataTable, DirectoryTree, Footer, Header, Input, Label, Log,
                             Markdown, ProgressBar, RadioButton, RadioSet, RichLog, Select, Static, TextArea)

from . import config, hardware, media
from .catalog import (ALIGNER_VRAM_GB, CONTENT_TYPES, CONTEXT_TOKENS, HELP, SPEECH_MODELS, TRANSLATOR_MODELS,
                      recommended_translator)
from .errors import Cancelled, ScribeError
from .llm import DEFAULT_URL, LMStudio, install_command
from .pipeline import STAGES, JobSettings, output_paths, run_job
from .subtitles import Line
from .usernotes import NOTES_EXT, combine

log = logging.getLogger(__name__)
MEDIA_EXT = {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma", ".mka", ".mp4", ".mkv", ".webm",
             ".mov", ".avi", ".wmv", ".ts", ".m4v", ".flv"}
LONG_FILE_S = 300


def clean_path(text: str) -> str:
    """Tidy a pasted / drag-and-dropped path."""
    t = text.strip().strip("'\"").strip()
    if t.startswith("& "):  # PowerShell drag-and-drop adds this
        t = t[2:].strip().strip("'\"")
    if sys.platform != "win32":
        t = t.replace("\\ ", " ")
    return os.path.expanduser(t)


def open_folder(path: Path) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        log.warning("couldn't open %s: %s", path, e)


# ======================================================================== dialogs

class Confirm(ModalScreen[str]):
    """A question with buttons. Returns the chosen button's value; Escape returns the last one."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, body: str, buttons: list[tuple[str, str, str]], tone: str = "warning"):
        super().__init__()
        self.title_text, self.body, self.buttons, self.tone = title, body, buttons, tone

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes=self.tone):
            yield Label(self.title_text, id="dialog-title")
            yield Markdown(self.body)
            with Horizontal(id="dialog-buttons"):
                for label, value, variant in self.buttons:
                    yield Button(label, variant=variant, name=value)

    def on_mount(self) -> None:
        self.query(Button).last().focus()  # the safest choice is last and focused

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.name)

    def action_cancel(self) -> None:
        self.dismiss(self.buttons[-1][1])


class PickerTree(DirectoryTree):
    def __init__(self, path: Path, extensions: set[str], **kw):
        self.extensions = extensions
        super().__init__(path, **kw)

    def filter_paths(self, paths):
        return [p for p in paths if not p.name.startswith(".")
                and (p.is_dir() or p.suffix.lower() in self.extensions)]


class FilePicker(ModalScreen[Path | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel"), Binding("backspace", "up", "Up a folder", show=True)]

    def __init__(self, start: Path, title: str = "Choose an audio or video file", extensions: set[str] = MEDIA_EXT):
        super().__init__()
        self.start = start if start.is_dir() else Path.home()
        self.title_text, self.extensions = title, extensions

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Label(self.title_text, id="dialog-title")
            yield Input(str(self.start), id="picker-path",
                        placeholder="Type a folder (e.g. D:\\) and press Enter")
            yield PickerTree(self.start, self.extensions, id="picker-tree")
            with Horizontal(id="dialog-buttons"):
                yield Button("Up a folder", name="up")
                yield Button("Cancel", name="cancel")

    def on_mount(self) -> None:
        self.query_one(PickerTree).focus()

    def _go(self, folder: Path) -> None:
        tree = self.query_one(PickerTree)
        tree.path = folder
        self.query_one("#picker-path", Input).value = str(folder)

    @on(Input.Submitted, "#picker-path")
    def typed(self, event: Input.Submitted) -> None:
        p = Path(clean_path(event.value))
        if p.is_file():
            self.dismiss(p)
        elif p.is_dir():
            self._go(p)
        else:
            self.notify("That folder doesn't exist.", severity="error")

    @on(DirectoryTree.FileSelected)
    def picked(self, event: DirectoryTree.FileSelected) -> None:
        self.dismiss(event.path)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.action_up() if event.button.name == "up" else self.dismiss(None)

    def action_up(self) -> None:
        cur = Path(self.query_one(PickerTree).path)
        if cur.parent != cur:
            self._go(cur.parent)

    def action_cancel(self) -> None:
        self.dismiss(None)


# ======================================================================== setup screen

def set_select(sel: Select, options: list[tuple[str, object]], value) -> None:
    """Replace a Select's options and choose `value`, making sure the shown label is refreshed
    (Textual keeps the old label if the selected value didn't change)."""
    with sel.prevent(Select.Changed):
        sel.set_options(options)
        others = [v for _, v in options if v != value]
        if others:
            sel.value = others[0]
        sel.value = value


def _estimates(lm: LMStudio, models: list[dict]) -> dict[str, float]:
    out = {}
    for m in models[:12]:
        e = lm.estimate_gb(str(m["key"]), CONTEXT_TOKENS)
        if e:
            out[str(m["key"])] = e
    return out


class SetupScreen(Screen):
    BINDINGS = [Binding("ctrl+o", "browse", "Open file"), Binding("ctrl+r", "start", "Start"),
                Binding("ctrl+q", "app.quit", "Quit")]

    def __init__(self, initial: Path | None = None, notes: str = "", notes_file: str = ""):
        super().__init__()
        self.cfg = config.load()
        self.initial, self.initial_notes, self.initial_notes_file = initial, notes, notes_file
        self.info: media.MediaInfo | None = None
        self.hw: hardware.Hardware | None = None
        self.lm_status = "checking"
        self.lm_models: list[dict] = []
        self.estimates: dict[str, float] = {}  # LM Studio's own memory estimates for downloaded models
        self.speech_touched = False   # user picked a speech model by hand
        self.help_key = "path"

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("Checking your hardware...", id="hw")
        with Horizontal(id="main"):
            with VerticalScroll(id="form"):
                yield Label("Audio or video file", classes="field")
                with Horizontal(classes="file-row"):
                    yield Input(placeholder="Paste or drag a file here, or press Browse", id="path",
                                tooltip="Any audio or video file. Your file is never modified.")
                    yield Button("Browse...", id="browse")
                yield Static("", id="fileinfo")
                yield Select([("Track 1", 0)], id="track", prompt="Audio track", allow_blank=False, classes="hidden")
                yield Label("What kind of audio is it?", classes="field")
                with RadioSet(id="content"):
                    for c in CONTENT_TYPES.values():
                        yield RadioButton(c.label, name=c.key, value=c.key == self.cfg.get("content", "interview"),
                                          tooltip=c.help)
                yield Label("Speech recognition model", classes="field")
                yield Select([("Checking your hardware...", "")], id="speech", allow_blank=False,
                             tooltip="Turns the Japanese speech into Japanese text. ★ = recommended for this content.")
                yield Label("Translation model (runs in LM Studio)", classes="field")
                yield Select([("Checking your hardware...", "")], id="translator", allow_blank=False,
                             tooltip="Translates the Japanese text into English. ★ = recommended for your GPU.")
                yield Label("Notes for the AI (optional, but helps a lot)", classes="field")
                yield Input(self.initial_notes, placeholder="e.g. Host: 田中 (Tanaka). Topic: her new anime role.",
                            id="notes", tooltip="Names and their English spelling, who's speaking, what it's about.")
                with Horizontal(classes="file-row"):
                    yield Input(self.initial_notes_file, placeholder="...and/or a notes file (text, Markdown, HTML)",
                                id="notes-file", tooltip="For longer notes, or ones you reuse. Your file is only read.")
                    yield Button("Browse...", id="browse-notes")
                yield Static("", id="notes-info")
                yield Checkbox("Let me check the AI's notes before translating", id="review_notes",
                               value=self.cfg.get("review_notes", True))
                yield Checkbox("Let me review the translation before saving", id="review_lines",
                               value=self.cfg.get("review_lines", True))
                yield Checkbox("Keep honorifics (-san, -chan, senpai...)", id="honorifics",
                               value=self.cfg.get("honorifics", True))
                yield Checkbox("Let the translator think before answering (slower)", id="think",
                               value=self.cfg.get("think", True))
                yield Checkbox("Also make an MKV with the cover art", id="mkv", value=self.cfg.get("mkv", True))
                yield Checkbox("Also save a copy of the video with subtitles embedded", id="embed",
                               value=self.cfg.get("embed", False), classes="hidden")
                with Collapsible(title="Advanced", collapsed=True):
                    yield Label("LM Studio address", classes="field")
                    yield Input(self.cfg.get("lmstudio_url", DEFAULT_URL), id="lmurl")
                yield Button("Start", id="start", variant="primary", disabled=True)
            yield Markdown(HELP["path"], id="help")
        yield Footer()

    # ---------------------------------------------------------------- startup
    def on_mount(self) -> None:
        self.app.sub_title = "Japanese → English subtitles"
        self.detect_environment()
        if self.initial:
            self.query_one("#path", Input).value = str(self.initial)
        self.query_one("#path", Input).focus()
        self._check_notes()

    @work(thread=True, exclusive=True, group="env")
    def detect_environment(self) -> None:
        hw = hardware.detect()
        self.app.call_from_thread(self._set_hw, hw)
        lm = LMStudio(self._lm_url())
        st = lm.status()
        if st == "installed":
            self.app.call_from_thread(self._set_lm, "starting", [])
            try:
                lm.start()
                st = "running"
            except ScribeError as e:
                log.warning("couldn't start LM Studio: %s", e)
                st = "start-failed"
        models, est = [], {}
        if st == "running":
            try:
                models = lm.models()
                est = _estimates(lm, models)
            except ScribeError:
                pass
        self.app.call_from_thread(self._set_lm, st, models, est)

    def _set_hw(self, hw: hardware.Hardware) -> None:
        self.hw = hw
        self._refresh_status()
        self._fill_speech()
        self._fill_translators()
        if not media.find_ffmpeg():
            self.offer_ffmpeg()

    def _set_lm(self, status: str, models: list[dict], estimates: dict | None = None) -> None:
        self.lm_status, self.lm_models, self.estimates = status, models, estimates or {}
        self._refresh_status()
        self._fill_translators()

    def _refresh_status(self) -> None:
        hw = self.hw.summary() if self.hw else "Checking your hardware..."
        lm = {
            "checking": "LM Studio: checking...",
            "starting": "LM Studio: starting...",
            "running": "LM Studio: [green]running ✓[/]",
            "missing": "LM Studio: [yellow]not installed (I'll offer to install it when you start)[/]",
            "unreachable": "LM Studio: [red]can't reach the address in Advanced[/]",
            "start-failed": "LM Studio: [red]installed but wouldn't start[/]",
        }.get(self.lm_status, self.lm_status)
        self.query_one("#hw", Static).update(f"{hw}\n{lm}")

    @work(exclusive=True, group="ffmpeg")
    async def offer_ffmpeg(self) -> None:
        answer = await self.app.push_screen_wait(Confirm(
            "ffmpeg is needed",
            "JPEN Scribe uses **ffmpeg** to read audio and video, and it isn't installed.\n\n"
            "I can download a private copy for JPEN Scribe (about 80 MB). It won't change anything else on "
            "your computer.",
            [("Download ffmpeg", "yes", "primary"), ("Quit", "no", "default")]))
        if answer != "yes":
            self.app.exit()
            return
        self.notify("Downloading ffmpeg...")
        try:
            await asyncio.to_thread(media.download_ffmpeg)
            self.notify("ffmpeg is ready.")
            self._probe_current()
        except ScribeError as e:
            await self.app.push_screen_wait(Confirm("Couldn't get ffmpeg", f"{e.message}\n\n{e.hint}",
                                                    [("Quit", "quit", "error")], "error"))
            self.app.exit()

    # ---------------------------------------------------------------- options
    def _content(self) -> str:
        btn = self.query_one("#content", RadioSet).pressed_button
        return btn.name if btn else "interview"

    def _lm_url(self) -> str:
        try:
            return self.query_one("#lmurl", Input).value.strip() or DEFAULT_URL
        except Exception:
            return self.cfg.get("lmstudio_url", DEFAULT_URL)

    def _fill_speech(self) -> None:
        sel = self.query_one("#speech", Select)
        rec = CONTENT_TYPES[self._content()].speech_model
        free = self.hw.vram_free_gb if self.hw and self.hw.accel == "cuda" else None
        opts = []
        for m in SPEECH_MODELS.values():
            fit = "" if free is None else ("" if free >= m.vram_gb else "  · CPU (slow)")
            opts.append((("★ " if m.key == rec else "  ") + f"{m.label}  · ~{m.vram_gb:.0f} GB{fit}", m.key))
        keep = sel.value if self.speech_touched and sel.value in SPEECH_MODELS else rec
        set_select(sel, opts, keep)

    def _translator_sizes(self) -> dict[str, float]:
        """Model key -> size in GB (downloaded models use their real size)."""
        sizes = {k: m.download_gb * 1e9 / hardware.GB for k, m in TRANSLATOR_MODELS.items()}
        for m in self.lm_models:
            if m.get("size_bytes"):
                sizes[str(m["key"])] = m["size_bytes"] / hardware.GB
        return sizes

    def _is_downloaded(self, key: str) -> bool:
        return any(str(m.get("key", "")).lower() == key.lower() for m in self.lm_models)

    def _fill_translators(self) -> None:
        if not self.hw:
            return
        sel = self.query_one("#translator", Select)
        rec = recommended_translator(self.hw.vram_total_gb if self.hw.accel != "cpu" else 0)
        sizes = self._translator_sizes()
        keys = list(TRANSLATOR_MODELS) + [str(m["key"]) for m in self.lm_models if m["key"] not in TRANSLATOR_MODELS]
        opts = []
        for k in keys:
            name = TRANSLATOR_MODELS[k].label if k in TRANSLATOR_MODELS else k
            fit = hardware.translator_fit(sizes[k], self.hw, self.estimates.get(k))
            mark = {"gpu": "✓", "partial": "⚠", "none": "✗"}[fit.level]
            dl = " · downloaded" if self._is_downloaded(k) else f" · {sizes[k]:.0f} GB download"
            opts.append((("★ " if k == rec else "  ") + f"{name}  {mark} {fit.text}{dl}", k))
        current = sel.value if sel.value in keys else self.cfg.get("translator", rec)
        set_select(sel, opts, current if current in keys else rec)
        if self.help_key == "translator":
            self._show_help("translator")

    @on(RadioSet.Changed, "#content")
    def content_changed(self) -> None:
        self._fill_speech()
        self._show_help("content")

    @on(Select.Changed, "#speech")
    def speech_changed(self) -> None:
        self.speech_touched = True
        self._show_help("speech")

    @on(Select.Changed, "#translator")
    def translator_changed(self) -> None:
        self._show_help("translator")

    @on(Input.Changed, "#lmurl")
    def lmurl_changed(self) -> None:
        self.lm_status = "checking"
        self._refresh_status()
        self.recheck_lm()

    @work(thread=True, exclusive=True, group="lm")
    def recheck_lm(self) -> None:
        import time

        time.sleep(0.8)  # wait until typing pauses
        lm = LMStudio(self._lm_url())
        st = lm.status()
        models = lm.models() if st == "running" else []
        self.app.call_from_thread(self._set_lm, st, models, _estimates(lm, models))

    # ---------------------------------------------------------------- help panel
    def on_descendant_focus(self, event) -> None:
        node = event.widget
        while node is not None and node is not self:
            if node.id in ("path", "browse", "track", "content", "speech", "translator", "notes", "notes-file",
                           "browse-notes", "review_notes", "review_lines", "honorifics", "think", "mkv", "embed", "lmurl"):
                self._show_help({"browse": "path", "notes-file": "notes", "browse-notes": "notes"}.get(node.id, node.id))
                return
            node = node.parent

    def _show_help(self, key: str) -> None:
        self.help_key = key
        if key == "speech":
            text = self._speech_help()
        elif key == "translator":
            text = self._translator_help()
        else:
            text = HELP.get(key, "")
        self.query_one("#help", Markdown).update(text)

    def _speech_help(self) -> str:
        rec = CONTENT_TYPES[self._content()].speech_model
        rows = ["## Speech recognition model",
                "Writes down the Japanese. A separate timing model (Qwen3-ForcedAligner) then lines each word up "
                "with the audio, so subtitles start and end with the speech.\n"]
        for m in SPEECH_MODELS.values():
            star = " ★ recommended" if m.key == rec else ""
            rows.append(f"**{m.label}**{star}  \n{m.help}  \n*GPU memory ~{m.vram_gb:.0f} GB · "
                        f"download {m.download_gb:.1f} GB (first use only)*\n")
        if self.hw:
            if self.hw.accel == "cuda":
                rows.append(f"Your GPU has **{self.hw.vram_free_gb:.1f} GB free**. "
                            f"The timing model needs ~{ALIGNER_VRAM_GB:.1f} GB, loaded after the speech model.")
            elif self.hw.accel == "mps":
                rows.append("Runs on your Mac's GPU (slower than NVIDIA, but fine).")
            else:
                rows.append("**No supported GPU**: this step will run on the CPU and be slow. "
                            "*Qwen3-ASR 0.6B (lite)* is the quickest choice.")
        return "\n".join(rows)

    def _translator_help(self) -> str:
        rows = ["## Translation model",
                "Runs in **LM Studio** (or its background engine, llmster). It first reads the whole transcript "
                "to write notes (summary, speakers, glossary), then translates in overlapping batches so it "
                "always sees what came before and after.\n",
                "✓ fits on your GPU · ⚠ part of it runs from system RAM: works, but several times slower · "
                "✗ too big for this PC's memory\n"]
        sizes = self._translator_sizes()
        for k, m in TRANSLATOR_MODELS.items():
            fit = hardware.translator_fit(sizes[k], self.hw, self.estimates.get(k)) if self.hw else None
            rows.append(f"**{m.label}** — {fit.text if fit else ''}  \n{m.help}  \n"
                        f"*needs ~{fit.need_gb if fit else 0:.0f} GB while running*\n")
        others = [m for m in self.lm_models if m["key"] not in TRANSLATOR_MODELS]
        if others:
            rows.append("Other models you've downloaded in LM Studio are listed too; quality varies.")
        if self.hw and self.hw.accel == "cuda":
            rows.append(f"\nYour PC: **{self.hw.vram_free_gb:.1f} GB** free GPU memory, "
                        f"**{self.hw.ram_free_gb:.0f} GB** free RAM.")
        return "\n".join(rows)

    # ---------------------------------------------------------------- file
    @on(Button.Pressed, "#browse")
    def action_browse(self) -> None:
        cur = Path(clean_path(self.query_one("#path", Input).value or "")).parent
        start = cur if str(cur) not in ("", ".") and cur.is_dir() else Path(self.cfg.get("last_dir", Path.home()))

        def chosen(p: Path | None):
            if p:
                self.query_one("#path", Input).value = str(p)

        self.app.push_screen(FilePicker(start), chosen)

    @on(Button.Pressed, "#browse-notes")
    def browse_notes(self) -> None:
        for field in ("#notes-file", "#path"):  # start next to the current notes file, or next to the audio
            cur = Path(clean_path(self.query_one(field, Input).value)).parent
            if str(cur) not in ("", ".") and cur.is_dir():
                break
        else:
            cur = Path(self.cfg.get("last_dir", Path.home()))

        def chosen(p: Path | None):
            if p:
                self.query_one("#notes-file", Input).value = str(p)

        self.app.push_screen(FilePicker(cur, "Choose a notes file (text, Markdown, HTML)", NOTES_EXT), chosen)

    def _notes(self) -> str:
        """The typed notes and the notes file together. Raises ScribeError if the file can't be used."""
        return combine(self.query_one("#notes", Input).value, clean_path(self.query_one("#notes-file", Input).value))

    @on(Input.Changed, "#notes")
    @on(Input.Changed, "#notes-file")
    def _check_notes(self) -> None:
        info = self.query_one("#notes-info", Static)
        try:
            notes = self._notes()
        except ScribeError as e:
            info.update(Text.assemble((e.message, "red"), " ", e.hint))
            return
        if self.query_one("#notes-file", Input).value.strip():
            info.update(Text.assemble(("✓ ", "green"), f"{len(notes):,} characters of notes"))
        else:
            info.update("")

    @on(Input.Changed, "#path")
    def path_changed(self) -> None:
        self._probe_current()

    def _probe_current(self) -> None:
        self.info = None
        self.query_one("#start", Button).disabled = True
        p = Path(clean_path(self.query_one("#path", Input).value))
        if not str(p) or str(p) == ".":
            self.query_one("#fileinfo", Static).update("")
            return
        if not p.is_file():
            self.query_one("#fileinfo", Static).update("[dim]No file at that path yet.[/]")
            return
        self.query_one("#fileinfo", Static).update("[dim]Reading file...[/]")
        self.probe(p)

    @work(thread=True, exclusive=True, group="probe")
    def probe(self, p: Path) -> None:
        try:
            if not media.find_ffmpeg():
                self.app.call_from_thread(self.query_one("#fileinfo", Static).update,
                                          "[yellow]Waiting for ffmpeg...[/]")
                return
            info = media.probe(p)
            self.app.call_from_thread(self._set_info, info)
        except ScribeError as e:
            self.app.call_from_thread(self.query_one("#fileinfo", Static).update,
                                      f"[red]{e.message}[/] {e.hint}")

    def _set_info(self, info: media.MediaInfo) -> None:
        self.info = info
        text = f"[green]✓[/] {info.describe()}"
        if info.duration > LONG_FILE_S:
            text += "  [dim](long file: processed in pieces split at pauses)[/]"
        self.query_one("#fileinfo", Static).update(text)
        track = self.query_one("#track", Select)
        set_select(track, [(t.label, t.index) for t in info.audio], info.audio[0].index)
        track.set_class(len(info.audio) < 2, "hidden")
        self.query_one("#mkv").set_class(info.has_video, "hidden")
        self.query_one("#embed").set_class(not info.has_video, "hidden")
        self.query_one("#start", Button).disabled = False

    # ---------------------------------------------------------------- start
    @on(Button.Pressed, "#start")
    def start_pressed(self) -> None:
        self.action_start()

    def action_start(self) -> None:
        if self.info and self.hw:
            self.start_job()
        elif not self.hw:
            self.notify("Still checking your hardware, one moment...")

    def _save_cfg(self, s: JobSettings) -> None:
        self.cfg.update(content=s.content, translator=s.translator, review_notes=s.review_notes,
                        review_lines=s.review_lines, honorifics=s.honorifics, think=s.think,
                        mkv=self.query_one("#mkv", Checkbox).value, embed=s.embed_video,
                        lmstudio_url=s.lmstudio_url, last_dir=str(s.source.parent))
        config.save(self.cfg)

    async def _ask(self, title, body, buttons, tone="warning") -> str:
        return await self.app.push_screen_wait(Confirm(title, body, buttons, tone))

    @work(exclusive=True, group="start")
    async def start_job(self) -> None:
        # Re-measure memory: other programs (or a previous job) may have changed what's free since startup.
        self.hw = await asyncio.to_thread(hardware.detect)
        self._refresh_status()
        info, hw = self.info, self.hw
        q = self.query_one
        try:
            notes = self._notes()  # read the file now, so edits made since it was picked count
        except ScribeError as e:
            await self._ask("There's a problem with the notes", f"{e.message}\n\n{e.hint}", [("OK", "no", "primary")],
                            "error")
            return
        s = JobSettings(
            source=info.path, audio_index=q("#track", Select).value, content=self._content(),
            speech_model=q("#speech", Select).value, translator=q("#translator", Select).value,
            notes=notes, review_notes=q("#review_notes", Checkbox).value,
            review_lines=q("#review_lines", Checkbox).value, honorifics=q("#honorifics", Checkbox).value,
            think=q("#think", Checkbox).value,
            make_mkv=q("#mkv", Checkbox).value, embed_video=q("#embed", Checkbox).value,
            lmstudio_url=self._lm_url(),
        )
        go_on = ("Continue", "yes", "primary")
        cancel = ("Cancel", "no", "default")

        # existing output files
        existing = [p for p in output_paths(s, info).values() if p.exists()]
        if existing:
            names = "\n".join(f"- `{p.name}`" for p in existing)
            if await self._ask("Replace existing files?", f"These already exist next to your file:\n\n{names}",
                               [("Replace them", "yes", "warning"), cancel]) != "yes":
                return

        # long files are processed in pieces
        if info.duration > LONG_FILE_S:
            if await self._ask(
                    "Long file: process it in pieces?",
                    f"This file is **{media.fmt_duration(info.duration)}** long. The timing model can only handle "
                    "about 5 minutes at once, so JPEN Scribe will work through it in short pieces, cut **only in "
                    "pauses between speech**.\n\nYour original file isn't cut or changed. The pieces are "
                    "temporary, and each subtitle is timed against the original file, so the result has no "
                    "seams.", [go_on, cancel], "info") != "yes":
                return

        # speech model memory
        sm = SPEECH_MODELS[s.speech_model]
        s.speech_device, warn = hardware.speech_device(hw, max(sm.vram_gb, ALIGNER_VRAM_GB))
        if warn and await self._ask("Speech recognition will be slow", warn, [go_on, cancel]) != "yes":
            return

        # LM Studio itself
        lm = LMStudio(s.lmstudio_url)
        status = self.lm_status if self.lm_status in ("running", "missing") else lm.status()
        if status == "unreachable":
            await self._ask("Can't reach LM Studio",
                            f"Nothing answered at `{lm.url}`. Make sure LM Studio is running there with its "
                            "server turned on, or fix the address under Advanced.", [("OK", "no", "primary")],
                            "error")
            return
        if status == "missing":
            size = TRANSLATOR_MODELS.get(s.translator)
            extra = f"\n\nIt will then download **{size.label}** ({size.download_gb:.0f} GB)." if size else ""
            if await self._ask(
                    "Install llmster?",
                    "Translation runs in **llmster**, LM Studio's free background engine, which isn't installed "
                    "yet. I'll install it with LM Studio's official installer:\n\n"
                    f"`{' '.join(install_command()[-1:])}`" + extra +
                    "\n\n(If you'd rather use the LM Studio desktop app, install that instead and restart "
                    "JPEN Scribe; both work.)",
                    [("Install", "yes", "primary"), cancel], "info") != "yes":
                return
            s.install_llmster = True

        # translation model memory
        size_gb = self._translator_sizes().get(s.translator)
        if lm.is_local and size_gb:
            fit = hardware.translator_fit(size_gb, hw, self.estimates.get(s.translator))
            s.translator_gpu = fit.gpu
            if fit.level == "partial":
                if await self._ask(
                        "The translator will run slowly",
                        f"This model needs about **{fit.need_gb:.0f} GB** while running, but your GPU has "
                        f"**{hw.vram_free_gb:.1f} GB** free. The rest will run from system RAM "
                        f"({fit.text}).\n\nThat works, but translation will be **several times slower**. "
                        "A smaller model would be faster. Continue anyway?",
                        [("Continue anyway", "yes", "warning"), ("Pick another model", "no", "default")]) != "yes":
                    return
            elif fit.level == "none":
                if await self._ask(
                        "This model won't fit in memory",
                        f"This model needs about **{fit.need_gb:.0f} GB**, which is more than your free GPU "
                        f"memory and free RAM combined ({hw.vram_free_gb:.1f} + {hw.ram_free_gb:.0f} GB).\n\n"
                        "Loading it will most likely fail, or make your computer extremely slow. **Continuing is "
                        "not advisable.** Are you REALLY sure?",
                        [("Yes, try anyway", "yes", "error"), ("No, pick another model", "no", "primary")],
                        "error") != "yes":
                    return
            if status == "running" and not self._is_downloaded(s.translator) and s.translator in TRANSLATOR_MODELS:
                m = TRANSLATOR_MODELS[s.translator]
                if await self._ask("Download the translation model?",
                                   f"**{m.label}** isn't downloaded yet. It's about **{m.download_gb:.0f} GB** and "
                                   "only needs downloading once.", [("Download", "yes", "primary"), cancel],
                                   "info") != "yes":
                    return

        self._save_cfg(s)
        self.app.push_screen(RunScreen(s, info))


# ======================================================================== running

class Bridge:
    """Lets the pipeline (in a worker thread) talk to the UI safely."""

    def __init__(self, screen: "RunScreen"):
        self.s, self.app = screen, screen.app
        self.cancel = threading.Event()
        self._ai_lock = threading.Lock()
        self._ai_queue: list[tuple[str, str]] = []

    def stage(self, key, state):
        self.app.call_from_thread(self.s.set_stage, key, state)

    def progress(self, frac, text):
        self.app.call_from_thread(self.s.set_progress, frac, text)

    def log(self, text):
        self.app.call_from_thread(self.s.write, text)

    def cancelled(self):
        return self.cancel.is_set()

    def ai(self, kind, text):
        """Live model output. Called for every token, so it's only queued here; the screen drains the queue
        a few times a second."""
        with self._ai_lock:
            self._ai_queue.append((kind, text))

    def take_ai(self) -> list[tuple[str, str]]:
        with self._ai_lock:
            items, self._ai_queue = self._ai_queue, []
        return items

    def _wait_for(self, screen):
        done, box = threading.Event(), {}

        def cb(result):
            box["r"] = result
            done.set()

        self.app.call_from_thread(self.app.push_screen, screen, cb)
        while not done.wait(0.2):
            if self.cancel.is_set():
                return None
        return box.get("r")

    def review_notes(self, notes):
        return self._wait_for(NotesReview(notes))

    def review_lines(self, lines):
        return bool(self._wait_for(LinesReview(lines)))


class RunScreen(Screen):
    BINDINGS = [Binding("escape", "cancel", "Cancel job"), Binding("a", "toggle_ai", "Show/hide AI output")]

    def __init__(self, settings: JobSettings, info: media.MediaInfo):
        super().__init__()
        self.settings, self.info = settings, info
        self.states = {k: "waiting" for k, _ in STAGES}
        self.bridge: Bridge | None = None
        self.finished = False
        self._ai_kind = ""  # what the live AI view is currently showing
        self._ai_col = 0    # cursor column in the live AI view, for wrapping

    def compose(self) -> ComposeResult:
        s = self.settings
        yield Header()
        yield Static(f"[b]{s.source.name}[/]  ·  {self.info.describe()}  ·  "
                     f"{SPEECH_MODELS[s.speech_model].label} → {s.translator}", id="job-title")
        with Horizontal(id="run-main"):
            yield Static(id="stages")
            with Vertical(id="run-right"):
                yield Label("", id="ptext")
                yield ProgressBar(id="pbar", show_eta=False)
                yield Label("Progress  [dim](press A for live AI output)[/]", id="view-title")
                yield RichLog(id="log", wrap=True, markup=True)
                yield Log(id="ai", max_lines=5000, classes="hidden")
        with Horizontal(id="run-buttons"):
            yield Button("Show AI output", id="toggle-ai")
            yield Button("Cancel", id="cancel", variant="error")
            yield Button("Back", id="back", classes="hidden")
            yield Button("Open log file", id="openlog", classes="hidden")
        yield Footer()

    def on_mount(self) -> None:
        self.bridge = Bridge(self)
        self._draw_stages()
        self.set_interval(0.2, self._drain_ai)
        self.run_pipeline()

    def action_toggle_ai(self) -> None:
        showing_ai = self.query_one("#ai").has_class("hidden")
        self.query_one("#ai").set_class(not showing_ai, "hidden")
        self.query_one("#log").set_class(showing_ai, "hidden")
        self.query_one("#view-title", Label).update(
            "Live AI output  [dim](thinking and answers as they're written · press A for progress)[/]"
            if showing_ai else "Progress  [dim](press A for live AI output)[/]")
        self.query_one("#toggle-ai", Button).label = "Show progress" if showing_ai else "Show AI output"

    def _drain_ai(self) -> None:
        if not self.bridge:
            return
        items = self.bridge.take_ai()
        if not items:
            return
        log_w = self.query_one("#ai", Log)
        width = max(20, (log_w.size.width or 100) - 2)
        out: list[str] = []
        for kind, text in items:
            if kind == "section":
                out.append(f"\n\n━━━━ {text} ━━━━\n")
                self._ai_kind, self._ai_col = "", 0
                continue
            if kind == "end":
                if self._ai_kind:
                    out.append("\n")
                self._ai_kind, self._ai_col = "", 0
                continue
            if kind == "note":
                out.append(f"\n[{text}]\n")
                self._ai_kind, self._ai_col = "", 0
                continue
            if kind != self._ai_kind:
                label = {"thinking": "── thinking ──", "answer": "── answer ──"}.get(kind, f"── {kind} ──")
                out.append(("\n" if self._ai_col else "") + label + "\n")
                self._ai_kind, self._ai_col = kind, 0
            out.append(self._wrap(text, width))
        log_w.write("".join(out))

    def _wrap(self, text: str, width: int) -> str:
        """Log widgets don't wrap, so insert line breaks as text streams in (CJK characters are two cells wide)."""
        buf = []
        for ch in text:
            if ch == "\n":
                self._ai_col = 0
            else:
                w = cell_len(ch)
                if self._ai_col + w > width:
                    buf.append("\n")
                    self._ai_col = 0
                self._ai_col += w
            buf.append(ch)
        return "".join(buf)

    def on_unmount(self) -> None:
        if self.bridge:  # e.g. the app is quitting mid-job: let the worker stop at the next step
            self.bridge.cancel.set()

    def _draw_stages(self) -> None:
        t = Text()
        icons = {"waiting": ("·", "dim"), "running": ("▶", "bold yellow"), "done": ("✓", "green"),
                 "skipped": ("–", "dim"), "failed": ("✗", "bold red")}
        for key, label in STAGES:
            icon, style = icons[self.states[key]]
            t.append(f" {icon} {label}\n", style=style)
        self.query_one("#stages", Static).update(t)

    def set_stage(self, key: str, state: str) -> None:
        self.states[key] = state
        self._draw_stages()

    def set_progress(self, frac: float | None, text: str) -> None:
        self.query_one("#ptext", Label).update(text)
        bar = self.query_one("#pbar", ProgressBar)
        if frac is None:
            bar.update(total=None)
        else:
            bar.update(total=100, progress=frac * 100)

    def write(self, text: str) -> None:
        self.query_one("#log", RichLog).write(text)

    @work(thread=True, exclusive=True, group="job")
    def run_pipeline(self) -> None:
        try:
            outputs = run_job(self.settings, self.info, self.bridge)
            self.app.call_from_thread(self._success, outputs)
        except Cancelled:
            self.app.call_from_thread(self._failed, "Cancelled.", "Nothing was saved. Progress so far is kept, "
                                      "so running the same file again picks up where this stopped.", False)
        except ScribeError as e:
            log.warning("job failed: %s", e)
            self.app.call_from_thread(self._failed, e.message, e.hint, False)
        except Exception as e:  # unexpected: keep the details in the log
            log.exception("unexpected error")
            from .__main__ import LOG_FILE

            self.app.call_from_thread(self._failed, f"Unexpected error: {type(e).__name__}: {e}",
                                      f"Full details are in the log file: {LOG_FILE}", True)

    def _success(self, outputs: list[Path]) -> None:
        self.finished = True
        self.app.switch_screen(DoneScreen(outputs))

    def _failed(self, message: str, hint: str, show_log: bool) -> None:
        self.finished = True
        for k, v in self.states.items():
            if v == "running":
                self.states[k] = "failed"
        self._draw_stages()
        self.write(f"\n[bold red]{message}[/]")
        if hint:
            self.write(hint)
        self.query_one("#ptext", Label).update(message)
        self.query_one("#pbar", ProgressBar).update(total=100, progress=0)
        self.query_one("#cancel").add_class("hidden")
        self.query_one("#back").remove_class("hidden")
        self.query_one("#openlog").set_class(not show_log, "hidden")
        self.query_one("#back").focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.action_cancel()
        elif event.button.id == "toggle-ai":
            self.action_toggle_ai()
        elif event.button.id == "back":
            self.app.pop_screen()
        elif event.button.id == "openlog":
            from .__main__ import LOG_FILE

            open_folder(LOG_FILE.parent)

    def action_cancel(self) -> None:
        if self.finished:
            self.app.pop_screen()
            return
        self.bridge.cancel.set()
        btn = self.query_one("#cancel", Button)
        btn.label, btn.disabled = "Cancelling...", True
        self.write("[yellow]Cancelling after the current step...[/]")


# ======================================================================== review screens

class NotesReview(Screen[str | None]):
    BINDINGS = [Binding("ctrl+s", "accept", "Continue"), Binding("escape", "reject", "Cancel job")]

    def __init__(self, notes: str):
        super().__init__()
        self.notes = notes

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("[b]Check the AI's notes[/]  The translator will follow these. Fix any names or terms "
                     "(e.g. `佐藤 = Sato`), add anything it missed, then press [b]Ctrl+S[/] or Continue.",
                     id="review-intro")
        yield TextArea(self.notes, id="notes-edit", language="markdown", soft_wrap=True)
        with Horizontal(id="run-buttons"):
            yield Button("Continue translating", variant="primary", id="ok")
            yield Button("Cancel job", id="no")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(TextArea).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.action_accept() if event.button.id == "ok" else self.action_reject()

    def action_accept(self) -> None:
        self.dismiss(self.query_one(TextArea).text)

    @work
    async def action_reject(self) -> None:
        if await self.app.push_screen_wait(Confirm("Cancel the job?", "Nothing will be saved. The transcript and "
                                                   "notes are kept, so trying again later is quick.",
                                                   [("Cancel job", "yes", "error"),
                                                    ("Keep going", "no", "primary")])) == "yes":
            self.dismiss(None)


class EditLine(ModalScreen[tuple[str, str] | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, line: Line):
        super().__init__()
        self.line = line

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="info"):
            yield Label(f"Edit line at {media.fmt_duration(self.line.start)}", id="dialog-title")
            yield Label("Japanese")
            yield Input(self.line.ja, id="ja")
            yield Label("English")
            yield Input(self.line.en, id="en")
            with Horizontal(id="dialog-buttons"):
                yield Button("Save", variant="primary", id="save")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self.query_one("#en", Input).focus()

    @on(Input.Submitted)
    def submitted(self) -> None:
        self._save()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self._save() if event.button.id == "save" else self.dismiss(None)

    def _save(self) -> None:
        self.dismiss((self.query_one("#ja", Input).value.strip(), self.query_one("#en", Input).value.strip()))

    def action_cancel(self) -> None:
        self.dismiss(None)


class LinesReview(Screen[bool]):
    BINDINGS = [Binding("enter", "edit", "Edit line", priority=True), Binding("f", "next_flag", "Next flagged"),
                Binding("ctrl+s", "accept", "Save subtitles"), Binding("escape", "reject", "Cancel job")]

    def __init__(self, lines: list[Line]):
        super().__init__()
        self.lines = lines

    def compose(self) -> ComposeResult:
        flagged = sum(1 for ln in self.lines if ln.flag == "!")
        fixed = sum(1 for ln in self.lines if ln.flag == "✎")
        yield Header()
        yield Static(f"[b]Review the translation[/]  {len(self.lines)} lines · {fixed} with ✎ (AI corrected the "
                     f"Japanese) · {flagged} with ! (not translated). [b]Enter[/] edits a line, [b]F[/] jumps "
                     "to the next marked one, [b]Ctrl+S[/] saves.", id="review-intro")
        yield DataTable(id="table", cursor_type="row", zebra_stripes=True)
        yield Static("", id="detail")
        with Horizontal(id="run-buttons"):
            yield Button("Save subtitles", variant="primary", id="ok")
            yield Button("Cancel job", id="no")
        yield Footer()

    def on_mount(self) -> None:
        t = self.query_one(DataTable)
        t.add_columns("Time", "", "Japanese", "English")
        for i, ln in enumerate(self.lines):
            t.add_row(media.fmt_duration(ln.start), ln.flag, ln.ja, ln.en, key=str(i))
        t.focus()
        self._detail(0)

    def _detail(self, i: int) -> None:
        if 0 <= i < len(self.lines):
            ln = self.lines[i]
            self.query_one("#detail", Static).update(Text.assemble(
                (f"{media.fmt_duration(ln.start)}  ", "dim"), (ln.ja, "bold"), "\n", (ln.en or "(no translation)")))

    @on(DataTable.RowHighlighted)
    def highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._detail(event.cursor_row)

    def action_edit(self) -> None:
        if isinstance(self.focused, Button):  # Enter on a button should press it, not edit a line
            self.focused.press()
            return
        t = self.query_one(DataTable)
        i = t.cursor_row
        if not (0 <= i < len(self.lines)):
            return

        def done(result):
            if result:
                ln = self.lines[i]
                ln.ja, ln.en = result
                ln.flag = "" if ln.en else "!"
                t.update_cell_at((i, 1), ln.flag)
                t.update_cell_at((i, 2), ln.ja)
                t.update_cell_at((i, 3), ln.en)
                self._detail(i)

        self.app.push_screen(EditLine(self.lines[i]), done)

    def action_next_flag(self) -> None:
        t = self.query_one(DataTable)
        n = len(self.lines)
        for step in range(1, n + 1):
            j = (t.cursor_row + step) % n
            if self.lines[j].flag:
                t.move_cursor(row=j)
                return
        self.notify("No marked lines.")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.action_accept() if event.button.id == "ok" else self.action_reject()

    def action_accept(self) -> None:
        self.dismiss(True)

    @work
    async def action_reject(self) -> None:
        if await self.app.push_screen_wait(Confirm("Cancel the job?", "Your edits in this review will be lost "
                                                   "(the translation itself is kept for next time).",
                                                   [("Cancel job", "yes", "error"), ("Keep reviewing", "no",
                                                                                     "primary")])) == "yes":
            self.dismiss(False)


# ======================================================================== done

class DoneScreen(Screen):
    BINDINGS = [Binding("o", "open", "Open folder"), Binding("n", "another", "Another file"),
                Binding("q", "app.quit", "Quit")]

    def __init__(self, outputs: list[Path]):
        super().__init__()
        self.outputs = outputs

    def compose(self) -> ComposeResult:
        files = "\n".join(f"- `{p.name}`" for p in self.outputs)
        yield Header()
        yield Markdown(f"# ✓ Done\n\nSaved next to your file in `{self.outputs[0].parent}`:\n\n{files}\n\n"
                       "Most players load `Name.en.srt` automatically when it sits next to the file. "
                       "In the MKV, English subtitles are on by default and Japanese is the second track.",
                       id="done")
        with Horizontal(id="run-buttons"):
            yield Button("Open folder", variant="primary", id="open")
            yield Button("Process another file", id="another")
            yield Button("Quit", id="quit")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#open").focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        {"open": self.action_open, "another": self.action_another, "quit": self.app.exit}[event.button.id]()

    def action_open(self) -> None:
        open_folder(self.outputs[0].parent)

    def action_another(self) -> None:
        self.app.pop_screen()


# ======================================================================== app

class ScribeApp(App):
    TITLE = "JPEN Scribe"
    CSS = """
    #hw { padding: 0 1; background: $boost; color: $text-muted; }
    #main { height: 1fr; }
    #form { width: 3fr; padding: 0 1; }
    #help { width: 2fr; border-left: tall $primary 40%; padding: 0 1; overflow-y: auto; }
    .field { margin-top: 1; color: $text-accent; text-style: bold; }
    .file-row { height: auto; }
    #path, #notes-file { width: 1fr; }
    #fileinfo, #notes-info { margin: 0 1; }
    #content { width: 100%; }
    #start { margin: 1 0 2 0; width: 100%; }
    .hidden { display: none; }
    Checkbox { border: none; padding: 0; }

    Confirm, FilePicker, EditLine { align: center middle; }
    #dialog { width: 72; max-width: 95%; height: auto; max-height: 90%; padding: 1 2; background: $panel;
              border: thick $warning; }
    #dialog.info { border: thick $primary; }
    #dialog.error { border: thick $error; }
    #dialog Markdown { margin: 0; }
    #dialog-title { text-style: bold; width: 100%; margin-bottom: 1; }
    #dialog-buttons { height: auto; align-horizontal: right; margin-top: 1; }
    #dialog-buttons Button { margin-left: 1; }
    #picker { width: 90%; height: 85%; padding: 1 2; background: $panel; border: thick $primary; }
    #picker-tree { height: 1fr; }

    #job-title { padding: 0 1; background: $boost; }
    #run-main { height: 1fr; }
    #stages { width: 28; padding: 1 1; border-right: tall $primary 40%; }
    #run-right { padding: 1 2; }
    #ptext { margin-bottom: 1; }
    #pbar { margin-bottom: 1; }
    #log, #ai { height: 1fr; border: round $primary 30%; }
    #view-title { margin-bottom: 0; }
    #run-buttons { height: auto; padding: 0 1; align-horizontal: right; }
    #run-buttons Button { margin-left: 1; }

    #review-intro { padding: 1 1; }
    #notes-edit { height: 1fr; }
    #table { height: 1fr; }
    #detail { height: auto; min-height: 3; padding: 0 1; border-top: tall $primary 40%; }
    #done { padding: 1 2; height: 1fr; }
    """

    def __init__(self, initial: Path | None = None, notes: str = "", notes_file: str = ""):
        super().__init__()
        self.initial, self.initial_notes, self.initial_notes_file = initial, notes, notes_file

    def on_mount(self) -> None:
        self.push_screen(SetupScreen(self.initial, self.initial_notes, self.initial_notes_file))
