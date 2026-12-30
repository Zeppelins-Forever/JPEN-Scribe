"""The terminal UI (Textual)."""

import asyncio
import logging
import threading
import time
from dataclasses import replace
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from rich.cells import cell_len
from rich.markup import escape
from textual.widgets import (Button, Checkbox, Collapsible, DataTable, Footer, Header, Input, Label, Log, Markdown,
                             ProgressBar, RadioButton, RadioSet, RichLog, Select, Static, TextArea)
from textual.worker import get_current_worker

from . import config, hardware, media, services
from .batch import Item, Scan, notes_path, run_batch, scan
from .catalog import (ALIGNER_VRAM_GB, CONTENT_TYPES, CONTEXT_TOKENS, HELP, SPEECH_MODELS, TRANSLATOR_MODELS,
                      recommended_translator)
from .dialogs import Confirm, FileList, FilePicker, ServiceSetup, clean_path, open_folder
from .errors import Cancelled, ScribeError
from .llm import DEFAULT_URL, LMStudio, install_command
from .pipeline import STAGES, JobSettings, output_paths, run_job, save_text
from .services import SERVICE
from .subtitles import Line
from .usernotes import NOTES_EXT, combine

log = logging.getLogger(__name__)
LONG_FILE_S = 300
SETUP = "setup-service"  # the menu entry that opens the AI service window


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
        self.speech_touched = self.cfg.get("speech") == SERVICE  # user picked a speech model by hand
        self.services = {p: services.load(self.cfg, p) for p in ("speech", "translate")}
        self.chosen = {"speech": "", "translator": ""}  # last real choice, to go back to if service setup is cancelled
        self.scan: Scan | None = None  # what's in the chosen folder
        self.help_key = "path"

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("Checking your hardware...", id="hw")
        with Horizontal(id="main"):
            with VerticalScroll(id="form"):
                yield Label("Audio or video file", classes="field", id="path-label")
                with Horizontal(classes="file-row"):
                    yield Input(placeholder="Paste or drag a file here, or press Browse", id="path",
                                tooltip="Any audio or video file. Your file is never modified.")
                    yield Button("Browse...", id="browse")
                with Horizontal(classes="file-row"):
                    yield Static("", id="fileinfo")
                    yield Button("View list", id="view-list", compact=True, classes="hidden")
                yield Checkbox("Process a whole folder", id="folder", tooltip="Do many files in one go, unattended.")
                yield Checkbox("Include the folders inside it", id="recursive", classes="folder-only hidden",
                               value=self.cfg.get("recursive", True))
                yield Checkbox("Skip files that already have English subtitles", id="skip-done",
                               classes="folder-only hidden", value=self.cfg.get("skip_done", True))
                yield Select([("Track 1", 0)], id="track", prompt="Audio track", allow_blank=False, classes="hidden")
                yield Label("What kind of audio is it?", classes="field")
                with RadioSet(id="content"):
                    for c in CONTENT_TYPES.values():
                        yield RadioButton(c.label, name=c.key, value=c.key == self.cfg.get("content", "interview"),
                                          tooltip=c.help)
                yield Label("Speech recognition model", classes="field")
                yield Select([("Checking your hardware...", "")], id="speech", allow_blank=False,
                             tooltip="Turns the Japanese speech into Japanese text. ★ = recommended for this content.")
                yield Label("Translation model", classes="field")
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
                yield Checkbox("Save the AI's notes to a text file", id="save-notes",
                               value=self.cfg.get("save_notes", False))
                with Horizontal(id="notes-dir-row", classes="file-row"):
                    yield Input(self.cfg.get("notes_dir", ""), id="notes-dir",
                                placeholder="Folder (empty: next to each file)")
                    yield Button("Browse...", id="browse-notes-dir")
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
        self.query_one("#notes-dir-row").set_class(not self.cfg.get("save_notes", False), "hidden")
        if self.initial:
            self.query_one("#folder", Checkbox).value = self.initial.is_dir()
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
        opts += self._service_options("speech")
        wanted = self.chosen["speech"] or self.cfg.get("speech")
        keep = wanted if self.speech_touched and wanted in [k for _, k in opts] else rec
        set_select(sel, opts, keep)
        self.chosen["speech"] = keep

    def _service_options(self, purpose: str) -> list[tuple[str, str]]:
        s = self.services[purpose]
        if s:
            return [(f"  {s.name}", SERVICE), ("  Change the AI service...", SETUP)]
        return [("  Use an online or other AI service...", SETUP)]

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
        opts += self._service_options("translate")
        keys += [SERVICE] if self.services["translate"] else []
        current = self.chosen["translator"] or self.cfg.get("translator", rec)
        set_select(sel, opts, current if current in keys else rec)
        if current in keys or self.lm_status not in ("checking", "starting"):  # else it may be listed once LM Studio is up
            self.chosen["translator"] = sel.value
        if self.help_key == "translator":
            self._show_help("translator")

    @on(RadioSet.Changed, "#content")
    def content_changed(self) -> None:
        self._fill_speech()
        self._show_help("content")

    @on(Select.Changed, "#speech")
    def speech_changed(self) -> None:
        by_hand = self.query_one("#speech", Select).value != self.chosen["speech"]  # not just filled in by us
        if self._picked("speech", "speech"):
            self.speech_touched = self.speech_touched or by_hand
            self._show_help("speech")

    def _picked(self, field: str, purpose: str) -> bool:
        """Remember the choice in a model menu, or open the service window if that's what was chosen (False)."""
        value = self.query_one(f"#{field}", Select).value
        if value != SETUP:
            self.chosen[field] = value
            return True

        def done(s: services.Service | None):
            if s:
                self.services[purpose] = s
                services.remember(self.cfg, s)
                config.save(self.cfg)
                self.chosen[field] = SERVICE
                self.speech_touched = self.speech_touched or field == "speech"
            self._fill_speech() if field == "speech" else self._fill_translators()
            self._show_help(field)

        self.app.push_screen(ServiceSetup(purpose, self.services[purpose]), done)
        return False

    @on(Select.Changed, "#translator")
    def translator_changed(self) -> None:
        if self._picked("translator", "translate"):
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
            key = {"browse": "path", "view-list": "folder", "recursive": "folder", "skip-done": "folder",
                   "notes-file": "notes", "browse-notes": "notes", "notes-dir": "save-notes",
                   "browse-notes-dir": "save-notes"}.get(node.id, node.id)
            if key in ("speech", "translator") or key in HELP:
                self._show_help("folder" if key == "path" and self._folder_mode() else key)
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
        if self.chosen["speech"] == SERVICE:
            return self._service_help("speech")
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
        if self.chosen["translator"] == SERVICE:
            return self._service_help("translate")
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

    def _service_help(self, purpose: str) -> str:
        s = self.services[purpose]
        text = HELP["service-" + purpose].format(host=s.host, model=s.model)
        return text + "\n\nTo change it, open the menu and choose *Change the AI service*."

    # ---------------------------------------------------------------- file or folder
    def _folder_mode(self) -> bool:
        return self.query_one("#folder", Checkbox).value

    def _path(self) -> Path | None:
        text = clean_path(self.query_one("#path", Input).value)
        return Path(text) if text else None

    @on(Checkbox.Changed, "#folder")
    def folder_toggled(self) -> None:
        on_ = self._folder_mode()
        self.query(".folder-only").set_class(not on_, "hidden")
        for one_file_only in ("#review_notes", "#review_lines"):
            self.query_one(one_file_only).set_class(on_, "hidden")
        self.query_one("#track").add_class("hidden")  # comes back when a file with several tracks is chosen
        self.query_one("#path-label", Label).update("Folder of audio or video files" if on_ else "Audio or video file")
        box, p = self.query_one("#path", Input), self._path()
        box.placeholder = "Paste or drag a folder here, or press Browse" if on_ else \
            "Paste or drag a file here, or press Browse"
        self._show_help("folder" if on_ else "path")
        if on_ and p and p.is_file():
            box.value = str(p.parent)  # triggers the scan
        else:
            self._probe_current()

    @on(Checkbox.Changed, "#recursive")
    def recursive_toggled(self) -> None:
        if self._folder_mode():
            self._probe_current()

    @on(Checkbox.Changed, "#skip-done")
    def skip_done_toggled(self) -> None:
        if self.scan:
            self._set_scan(self.scan)

    @on(Button.Pressed, "#view-list")
    def view_list(self) -> None:
        if self.scan:
            self.app.push_screen(FileList(self.scan, self.query_one("#skip-done", Checkbox).value))

    @on(Button.Pressed, "#browse")
    def action_browse(self) -> None:
        p = self._path()
        cur = p if p and p.is_dir() else p.parent if p else None
        start = cur if cur and cur.is_dir() else Path(self.cfg.get("last_dir", Path.home()))

        def chosen(p: Path | None):
            if p:
                self.query_one("#path", Input).value = str(p)

        self.app.push_screen(FilePicker(start, "Choose a folder of audio or video files", mode="folder")
                             if self._folder_mode() else FilePicker(start), chosen)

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

    @on(Checkbox.Changed, "#save-notes")
    def save_notes_toggled(self, event: Checkbox.Changed) -> None:
        self.query_one("#notes-dir-row").set_class(not event.value, "hidden")

    @on(Button.Pressed, "#browse-notes-dir")
    def browse_notes_dir(self) -> None:
        box, p = self.query_one("#notes-dir", Input), self._path()
        cur = Path(clean_path(box.value)) if box.value.strip() else p if p and p.is_dir() else p.parent if p else None
        start = cur if cur and cur.is_dir() else Path(self.cfg.get("last_dir", Path.home()))

        def chosen(folder: Path | None):
            if folder:
                box.value = str(folder)

        self.app.push_screen(FilePicker(start, "Choose where to save the AI's notes", mode="folder"), chosen)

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
        self.info = self.scan = None
        start = self.query_one("#start", Button)
        start.disabled, start.label = True, "Start"
        self.query_one("#view-list").add_class("hidden")
        self.workers.cancel_group(self, "probe")
        p, folder_mode = self._path(), self._folder_mode()
        if not p:
            self.query_one("#fileinfo", Static).update("")
            return
        if p.is_dir() if not folder_mode else p.is_file():
            self.query_one("#fileinfo", Static).update(
                "[yellow]That's a folder. Tick the box below to process everything in it.[/]" if not folder_mode else
                "[yellow]That's a file. Untick the box below to process just this one.[/]")
            return
        if folder_mode:
            if p.is_dir():
                self.query_one("#fileinfo", Static).update("[dim]Looking for audio and video...[/]")
                self.scan_folder(p, self.query_one("#recursive", Checkbox).value)
            else:
                self.query_one("#fileinfo", Static).update("[dim]No folder at that path yet.[/]")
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
                                      Text.assemble((e.message, "red"), " ", e.hint))

    @work(thread=True, exclusive=True, group="probe")
    def scan_folder(self, folder: Path, recursive: bool) -> None:
        worker, say = get_current_worker(), self.query_one("#fileinfo", Static).update
        time.sleep(0.4)  # wait until typing pauses
        shown = 0.0

        def progress(n: int, total: int):
            nonlocal shown
            if time.time() - shown > 0.3 and not worker.is_cancelled:
                shown = time.time()
                self.app.call_from_thread(say, f"[dim]Checking files... {n}/{total}[/]")

        try:
            if worker.is_cancelled:
                return
            if not media.find_ffmpeg():
                self.app.call_from_thread(say, "[yellow]Waiting for ffmpeg...[/]")
                return
            found = scan(folder, recursive, progress, lambda: worker.is_cancelled)
            if not worker.is_cancelled:
                self.app.call_from_thread(self._set_scan, found)
        except Cancelled:
            pass

    def _set_scan(self, found: Scan) -> None:
        self.scan = found
        todo = found.todo(self.query_one("#skip-done", Checkbox).value)
        length = media.fmt_duration(sum(i.info.duration for i in todo))
        left_out = len(found.items) - len(todo) + len(found.skipped)
        text = f"[green]✓[/] {_files(len(todo))} to process · {length}" if todo else "[yellow]Nothing to process here.[/]"
        self.query_one("#fileinfo", Static).update(text + (f"  [dim]({left_out} skipped)[/]" if left_out else ""))
        self.query_one("#view-list").set_class(not (found.items or found.skipped), "hidden")
        videos = [i.info.has_video for i in todo]
        self.query_one("#mkv").set_class(bool(videos) and all(videos), "hidden")
        self.query_one("#embed").set_class(not any(videos), "hidden")
        start = self.query_one("#start", Button)
        start.disabled, start.label = not todo, f"Start ({_files(len(todo))})" if todo else "Start"

    def _set_info(self, info: media.MediaInfo) -> None:
        self.info = info
        text = f"[green]✓[/] {info.describe()}"
        if info.duration > LONG_FILE_S:
            text += "  [dim](long file: processed in pieces split at pauses)[/]"
        self.query_one("#fileinfo", Static).update(text)
        track = self.query_one("#track", Select)
        set_select(track, [(t.label, t.index) for t in info.audio], info.default_track.index)
        track.set_class(len(info.audio) < 2, "hidden")
        self.query_one("#mkv").set_class(info.has_video, "hidden")
        self.query_one("#embed").set_class(not info.has_video, "hidden")
        self.query_one("#start", Button).disabled = False

    # ---------------------------------------------------------------- start
    @on(Button.Pressed, "#start")
    def start_pressed(self) -> None:
        self.action_start()

    def action_start(self) -> None:
        if (self.info or self.scan) and self.hw:
            if not self.query_one("#start", Button).disabled:
                self.start_job()
        elif not self.hw:
            self.notify("Still checking your hardware, one moment...")

    def _save_cfg(self, s: JobSettings) -> None:
        self.cfg.update(content=s.content, translator=s.translator, review_notes=s.review_notes,
                        review_lines=s.review_lines, honorifics=s.honorifics, think=s.think,
                        mkv=self.query_one("#mkv", Checkbox).value, embed=s.embed_video,
                        lmstudio_url=s.lmstudio_url, last_dir=str(self.scan.folder if self.scan else s.source.parent),
                        speech=SERVICE if s.speech_service else "", recursive=self.query_one("#recursive", Checkbox).value,
                        skip_done=self.query_one("#skip-done", Checkbox).value,
                        save_notes=self.query_one("#save-notes", Checkbox).value,
                        notes_dir=self.query_one("#notes-dir", Input).value.strip())
        config.save(self.cfg)

    async def _ask(self, title, body, buttons, tone="warning") -> str:
        return await self.app.push_screen_wait(Confirm(title, body, buttons, tone))

    @work(exclusive=True, group="start")
    async def start_job(self) -> None:
        # Re-measure memory: other programs (or a previous job) may have changed what's free since startup.
        self.hw = await asyncio.to_thread(hardware.detect)
        self._refresh_status()
        q, checked = self.query_one, lambda name: self.query_one(f"#{name}", Checkbox).value
        found = self.scan if self._folder_mode() else None
        items = found.todo(checked("skip-done")) if found else []
        if not items and not self.info:
            return
        info = items[0].info if items else self.info
        try:
            notes = self._notes()  # read the file now, so edits made since it was picked count
        except ScribeError as e:
            await self._ask("There's a problem with the notes", f"{e.message}\n\n{e.hint}", [("OK", "no", "primary")],
                            "error")
            return
        notes_dir = clean_path(q("#notes-dir", Input).value)
        notes_dir = Path(notes_dir).absolute() if notes_dir else None
        s = JobSettings(
            source=info.path, audio_index=info.default_track.index if found else q("#track", Select).value,
            content=self._content(), speech_model=q("#speech", Select).value, translator=q("#translator", Select).value,
            notes=notes, review_notes=checked("review_notes") and not found,
            review_lines=checked("review_lines") and not found, honorifics=checked("honorifics"), think=checked("think"),
            make_mkv=checked("mkv"), embed_video=checked("embed"), lmstudio_url=self._lm_url(),
            speech_service=self.services["speech"] if q("#speech", Select).value == SERVICE else None,
            translate_service=self.services["translate"] if q("#translator", Select).value == SERVICE else None,
            notes_file=notes_path(info.path, notes_dir) if checked("save-notes") else None,
        )
        go_on = ("Continue", "yes", "primary")
        cancel = ("Cancel", "no", "default")

        if found:
            redo = sum(i.done for i in items)
            if redo and await self._ask(
                    "Replace existing subtitles?", f"{_files(redo)} in this folder already have English subtitles. They "
                    "will be done again and replaced.\n\nTo leave them alone, go back and tick *Skip files that already "
                    "have English subtitles*.", [("Replace them", "yes", "warning"), cancel]) != "yes":
                return
        elif not await self._confirm_file(s, info, go_on, cancel):
            return
        if not await (self._check_services(s) if s.speech_service or s.translate_service else asyncio.sleep(0, True)):
            return

        # speech model memory
        sm = s.speech
        s.speech_device, warn = hardware.speech_device(self.hw, max(sm.vram_gb, ALIGNER_VRAM_GB))
        if warn and not s.speech_service and await self._ask("Speech recognition will be slow", warn,
                                                             [go_on, cancel]) != "yes":
            return
        if not s.translate_service and not await self._check_translator(s, cancel):
            return

        self._save_cfg(s)
        if not found:
            self.app.push_screen(RunScreen(s, info))
            return

        def for_item(item: Item) -> JobSettings:
            return replace(s, source=item.info.path, audio_index=item.info.default_track.index,
                           notes_file=notes_path(item.info.path, notes_dir, found.folder) if s.notes_file else None)

        def back(_):
            self._probe_current()  # some files are done now

        self.app.push_screen(BatchScreen(s, items, found.folder, for_item), back)

    async def _confirm_file(self, s: JobSettings, info: media.MediaInfo, go_on, cancel) -> bool:
        # existing output files
        existing = [p for p in output_paths(s, info).values() if p.exists()]
        if existing:
            names = "\n".join(f"- `{p.name}`" for p in existing)
            if await self._ask("Replace existing files?", f"These already exist:\n\n{names}",
                               [("Replace them", "yes", "warning"), cancel]) != "yes":
                return False

        # long files are processed in pieces
        return info.duration <= LONG_FILE_S or await self._ask(
            "Long file: process it in pieces?",
            f"This file is **{media.fmt_duration(info.duration)}** long. The timing model can only handle "
            "about 5 minutes at once, so JPEN Scribe will work through it in short pieces, cut **only in "
            "pauses between speech**.\n\nYour original file isn't cut or changed. The pieces are "
            "temporary, and each subtitle is timed against the original file, so the result has no "
            "seams.", [go_on, cancel], "info") == "yes"

    async def _check_services(self, s: JobSettings) -> bool:
        """Try the AI services now, so a wrong key doesn't come up only after minutes of other work."""
        for service in (s.speech_service, s.translate_service):
            if not service:
                continue
            self.notify(f"Checking {service.host}...")
            try:
                await asyncio.to_thread(services.test, service)
            except ScribeError as e:
                await self._ask("The AI service isn't working", f"**{service.name}**\n\n{e.message}\n\n{e.hint}\n\n"
                                "To change its settings, open the model menu and choose *Change the AI service*.",
                                [("OK", "no", "primary")], "error")
                return False
        return True

    async def _check_translator(self, s: JobSettings, cancel) -> bool:
        """Is LM Studio there, and will the chosen model fit? Asks about anything that needs a decision."""
        hw = self.hw
        # LM Studio itself
        lm = LMStudio(s.lmstudio_url)
        status = self.lm_status if self.lm_status in ("running", "missing") else lm.status()
        if status == "unreachable":
            await self._ask("Can't reach LM Studio",
                            f"Nothing answered at `{lm.url}`. Make sure LM Studio is running there with its "
                            "server turned on, or fix the address under Advanced.", [("OK", "no", "primary")],
                            "error")
            return False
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
                return False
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
                    return False
            elif fit.level == "none":
                if await self._ask(
                        "This model won't fit in memory",
                        f"This model needs about **{fit.need_gb:.0f} GB**, which is more than your free GPU "
                        f"memory and free RAM combined ({hw.vram_free_gb:.1f} + {hw.ram_free_gb:.0f} GB).\n\n"
                        "Loading it will most likely fail, or make your computer extremely slow. **Continuing is "
                        "not advisable.** Are you REALLY sure?",
                        [("Yes, try anyway", "yes", "error"), ("No, pick another model", "no", "primary")],
                        "error") != "yes":
                    return False
            if status == "running" and not self._is_downloaded(s.translator) and s.translator in TRANSLATOR_MODELS:
                m = TRANSLATOR_MODELS[s.translator]
                if await self._ask("Download the translation model?",
                                   f"**{m.label}** isn't downloaded yet. It's about **{m.download_gb:.0f} GB** and "
                                   "only needs downloading once.", [("Download", "yes", "primary"), cancel],
                                   "info") != "yes":
                    return False
        return True


def _files(n: int) -> str:
    return "1 file" if n == 1 else f"{n} files"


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
        self.app.call_from_thread(self.s.write, escape(text))  # file names may contain [brackets]

    def warn(self, text):
        self.warning = text
        self.app.call_from_thread(self.s.write, f"[yellow]Note: {escape(text)}[/]")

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
        return self._wait_for(NotesReview(notes, notes_path(self.s.settings.source)))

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
        yield Header()
        yield Static(self._title(), id="job-title")
        with Horizontal(id="run-main"):
            yield Static(id="stages")
            with Vertical(id="run-right"):
                yield from self.compose_files()
                yield Label("", id="ptext")
                yield ProgressBar(id="pbar", show_eta=False)
                yield Label("Progress  [dim](press A for live AI output)[/]", id="view-title")
                yield RichLog(id="log", wrap=True, markup=True)
                yield Log(id="ai", max_lines=5000, classes="hidden")
        with Horizontal(id="run-buttons"):
            yield Button("Show AI output", id="toggle-ai")
            yield Button("Cancel", id="cancel", variant="error")
            yield Button("Back", id="back", classes="hidden")
            yield Button("Open folder", id="openfolder", classes="hidden")
            yield Button("Open log file", id="openlog", classes="hidden")
        yield Footer()

    def _title(self) -> Text:
        s = self.settings
        return Text.assemble((s.source.name, "bold"), f"  ·  {self.info.describe()}  ·  {s.speech.label} → "
                             f"{s.translator_name}")

    def compose_files(self) -> ComposeResult:
        yield from ()  # BatchScreen shows its list of files here

    def make_bridge(self) -> Bridge:
        return Bridge(self)

    def on_mount(self) -> None:  # Textual also calls this for BatchScreen, so that only overrides make_bridge
        self.bridge = self.make_bridge()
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
        self.query_one("#ptext", Label).update(Text(text))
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
        self.write(f"\n[bold red]{escape(message)}[/]")
        if hint:
            self.write(escape(hint))
        self.query_one("#ptext", Label).update(Text(message))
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
            self.leave()
        elif event.button.id == "openlog":
            from .__main__ import LOG_FILE

            open_folder(LOG_FILE.parent)

    def leave(self) -> None:
        self.app.pop_screen()

    def action_cancel(self) -> None:
        if self.finished:
            self.leave()
        else:
            self._stop_now()

    def _stop_now(self) -> None:
        self.bridge.cancel.set()
        btn = self.query_one("#cancel", Button)
        btn.label, btn.disabled = "Cancelling...", True
        self.write("[yellow]Cancelling after the current step...[/]")


class BatchBridge(Bridge):
    def __init__(self, screen: "BatchScreen"):
        super().__init__(screen)
        self.finish_up = threading.Event()

    def file_state(self, n, state, note=""):
        self.app.call_from_thread(self.s.set_file, n, state, note)

    def stop_after_file(self):
        return self.finish_up.is_set()


class BatchScreen(RunScreen):
    """The same as for one file, plus the list of files. Never asks anything once it's running."""
    STYLES = {"in queue": "dim", "in progress": "bold yellow", "complete": "green", "no speech": "dim",
              "failed": "bold red"}

    def __init__(self, settings: JobSettings, items: list[Item], folder: Path, for_item):
        super().__init__(settings, items[0].info)
        self.items, self.folder, self.for_item = items, folder, for_item
        self.file_states = ["in queue"] * len(items)
        self.current, self.started = 0, 0.0
        self.pace: list[tuple[float, float]] = []  # (seconds taken, seconds of audio) for each finished file

    def compose_files(self) -> ComposeResult:
        yield DataTable(id="files", cursor_type="row", zebra_stripes=True)

    def make_bridge(self) -> BatchBridge:
        t = self.query_one("#files", DataTable)
        t.add_columns("State", "File", "Length", "")
        for i in self.items:
            t.add_row(Text("in queue", "dim"), Text(str(i.rel)), media.fmt_duration(i.info.duration), "")
        return BatchBridge(self)

    def _title(self) -> Text:
        t = Text.assemble((f"File {self.current + 1} of {len(self.items)}", "bold"), "  ·  ",
                          (self.items[self.current].info.path.name, "bold"),
                          f"  ·  {self.settings.speech.label} → {self.settings.translator_name}")
        if self.pace:
            took, audio = map(sum, zip(*self.pace))
            left = took / max(audio, 1) * sum(i.info.duration for i in self.items[self.current:])
            t.append(f"  ·  about {_long_time(left)} left", "dim")
        return t

    def set_file(self, n: int, state: str, note: str) -> None:
        self.file_states[n] = state
        t = self.query_one("#files", DataTable)
        t.update_cell_at((n, 0), Text(state, self.STYLES[state]), update_width=True)
        t.update_cell_at((n, 3), Text(note, "dim"), update_width=True)
        item = self.items[n]
        if state == "in progress":
            self.current, self.started, self.info = n, time.time(), item.info
            self.states = {k: "waiting" for k, _ in STAGES}
            self._draw_stages()
            self.query_one("#job-title", Static).update(self._title())
            self.write(f"\n[bold]━━ {n + 1} of {len(self.items)}: {escape(str(item.rel))}[/]")
            self.bridge.ai("section", f"File {n + 1} of {len(self.items)}: {item.rel}")
            t.move_cursor(row=n)
        elif state == "complete":
            self.pace.append((time.time() - self.started, item.info.duration))
            self.write("[green]Complete.[/]")
        elif note:
            self.write(f"[{'red' if state == 'failed' else 'yellow'}]{escape(note)}[/]")

    @work(thread=True, exclusive=True, group="job")
    def run_pipeline(self) -> None:
        problem = ""
        try:
            run_batch(self.items, self.for_item, self.bridge)
        except Cancelled:
            problem = "Stopped."
        except ScribeError as e:
            problem = str(e)
        except Exception as e:
            log.exception("unexpected error")
            problem = f"Unexpected error: {type(e).__name__}: {e}. Details are in the log file."
        self.app.call_from_thread(self._ended, problem)

    def _ended(self, problem: str) -> None:
        self.finished = True
        count = {s: self.file_states.count(s) for s in self.STYLES}
        summary = " · ".join(f"{n} {'not done' if s == 'in queue' else s}" for s, n in count.items() if n)
        self.write("")
        if problem:
            self.write(f"[bold yellow]{escape(problem)}[/]")
        self.write(f"[bold]{summary}[/]")
        if count["failed"] or count["in queue"]:
            self.write("To do the rest, go back and press Start again. Finished files are skipped, and a file that was "
                       "interrupted picks up where it stopped.")
        self.query_one("#job-title", Static).update(Text.assemble(("Finished" if not problem else "Stopped", "bold"),
                                                                  f"  ·  {summary}"))
        self.set_progress(1.0 if not problem else 0.0, summary)
        self.query_one("#cancel").add_class("hidden")
        self.query_one("#back").remove_class("hidden")
        self.query_one("#openfolder").remove_class("hidden")
        self.query_one("#openlog").set_class(not count["failed"], "hidden")
        self.query_one("#back").focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "openfolder":
            open_folder(self.folder)

    def leave(self) -> None:
        self.dismiss(None)

    @work(exclusive=True, group="ask")
    async def action_cancel(self) -> None:
        if self.finished:
            self.leave()
            return
        answer = await self.app.push_screen_wait(Confirm(
            "Stop processing?", "Finished files are kept. The current one picks up where it stopped next time.",
            [("Stop now", "now", "error"), ("Stop after this file", "after", "warning"), ("Keep going", "no", "primary")]))
        if self.finished:
            return
        if answer == "now":
            self._stop_now()
        elif answer == "after":
            self.bridge.finish_up.set()
            self.write("[yellow]Will stop after this file.[/]")


def _long_time(sec: float) -> str:
    minutes = max(1, round(sec / 60))
    return f"{minutes // 60}h {minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


# ======================================================================== review screens

class NotesReview(Screen[str | None]):
    BINDINGS = [Binding("ctrl+s", "accept", "Continue"), Binding("f2", "export", "Save notes to a file"),
                Binding("escape", "reject", "Cancel job")]

    def __init__(self, notes: str, save_as: Path):
        super().__init__()
        self.notes, self.save_as = notes, save_as

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("[b]Check the AI's notes[/]  The translator will follow these. Fix any names or terms "
                     "(e.g. `佐藤 = Sato`), add anything it missed, then press [b]Ctrl+S[/] or Continue.",
                     id="review-intro")
        yield TextArea(self.notes, id="notes-edit", language="markdown", soft_wrap=True)
        with Horizontal(id="run-buttons"):
            yield Button("Continue translating", variant="primary", id="ok")
            yield Button("Save notes to a file...", id="export")
            yield Button("Cancel job", id="no")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(TextArea).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        {"ok": self.action_accept, "export": self.action_export, "no": self.action_reject}[event.button.id]()

    def action_export(self) -> None:
        """Save what's in the box right now, edits included. The job carries on waiting."""
        def chosen(p: Path | None):
            if not p:
                return
            try:
                save_text(p, self.query_one(TextArea).text)
            except ScribeError as e:
                self.notify(f"{e.message} {e.hint}", severity="error", markup=False)
                return
            self.save_as = p  # start from here if they save again
            self.notify(f"Saved {p.name}", markup=False)

        self.app.push_screen(FilePicker(self.save_as.parent, "Save the notes to a file", {".txt", ".md"}, "save",
                                        self.save_as.name), chosen)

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
        home = self.outputs[0].parent
        files = "\n".join(f"- `{p.name if p.parent == home else p}`" for p in self.outputs)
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
    #path, #notes-file, #notes-dir, #fileinfo { width: 1fr; }
    #fileinfo, #notes-info { margin: 0 1; }
    .folder-only { margin-left: 3; }
    #content { width: 100%; }
    #start { margin: 1 0 2 0; width: 100%; }
    .hidden { display: none; }
    Checkbox { border: none; padding: 0; }

    Confirm, FilePicker, FileList, ServiceSetup, EditLine { align: center middle; }
    #dialog { width: 72; max-width: 95%; height: auto; max-height: 90%; padding: 1 2; background: $panel;
              border: thick $warning; }
    #dialog.info { border: thick $primary; }
    #dialog.error { border: thick $error; }
    #dialog Markdown { margin: 0; }
    #dialog-title { text-style: bold; width: 100%; margin-bottom: 1; }
    #dialog-buttons { height: auto; align-horizontal: right; margin-top: 1; }
    #dialog-buttons Button { margin-left: 1; }
    #picker { width: 90%; height: 85%; padding: 1 2; background: $panel; border: thick $primary; }
    #picker-tree, FileList #files { height: 1fr; }
    #service { width: 90; max-width: 95%; height: auto; max-height: 95%; padding: 1 2; background: $panel;
               border: thick $primary; }
    #service-form { height: auto; max-height: 32; }
    #sv-guide { margin: 1 0 0 0; padding: 0 1; }
    #sv-status { margin-top: 1; min-height: 2; }

    #job-title { padding: 0 1; background: $boost; }
    #run-main { height: 1fr; }
    #stages { width: 28; padding: 1 1; border-right: tall $primary 40%; }
    #run-right { padding: 1 2; }
    BatchScreen #files { height: auto; max-height: 40%; margin-bottom: 1; }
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
