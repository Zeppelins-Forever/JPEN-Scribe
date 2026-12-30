"""Pop-up windows of the terminal UI."""

import logging
import os
import subprocess
import sys
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (Button, Checkbox, DataTable, DirectoryTree, Input, Label, Markdown, Select, Static)

from . import media, services
from .batch import Scan
from .errors import ScribeError
from .services import PRESETS, Service

log = logging.getLogger(__name__)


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


# ======================================================================== files and folders

class PickerTree(DirectoryTree):
    def __init__(self, path: Path, extensions: set[str], **kw):
        self.extensions = extensions
        super().__init__(path, **kw)

    def filter_paths(self, paths):
        return [p for p in paths if not p.name.startswith(".")
                and (p.is_dir() or p.suffix.lower() in self.extensions)]


class FilePicker(ModalScreen[Path | None]):
    """Choose a file ("open"), a folder ("folder"), or a folder and file name to save to ("save")."""
    BINDINGS = [Binding("escape", "cancel", "Cancel"), Binding("backspace", "up", "Up a folder", show=True)]

    def __init__(self, start: Path, title: str = "Choose an audio or video file",
                 extensions: set[str] = media.MEDIA_EXT, mode: str = "open", name: str = ""):
        super().__init__()
        self.start = start if start.is_dir() else Path.home()
        self.title_text, self.extensions, self.mode, self.file_name = title, extensions, mode, name

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Label(self.title_text, id="dialog-title")
            yield Input(str(self.start), id="picker-path",
                        placeholder="Type a folder (e.g. D:\\) and press Enter")
            yield PickerTree(self.start, set() if self.mode == "folder" else self.extensions, id="picker-tree")
            if self.mode == "save":
                yield Label("File name")
                yield Input(self.file_name, id="picker-name")
            with Horizontal(id="dialog-buttons"):
                if self.mode != "open":
                    yield Button("Save here" if self.mode == "save" else "Choose this folder", name="ok",
                                 variant="primary")
                yield Button("Up a folder", name="up")
                yield Button("Cancel", name="cancel")

    def on_mount(self) -> None:
        self.query_one("#picker-name" if self.mode == "save" else "#picker-tree").focus()

    def _go(self, folder: Path) -> None:
        self.query_one(PickerTree).path = folder
        self.query_one("#picker-path", Input).value = str(folder)

    @on(Input.Submitted, "#picker-path")
    def typed(self, event: Input.Submitted) -> None:
        p = Path(clean_path(event.value))
        if p.is_dir():
            self._go(p)
        elif p.is_file() and self.mode == "open":
            self.dismiss(p)
        else:
            self.notify("That folder doesn't exist.", severity="error")

    @on(DirectoryTree.FileSelected)
    def picked(self, event: DirectoryTree.FileSelected) -> None:
        if self.mode == "save":
            self.query_one("#picker-path", Input).value = str(event.path.parent)
            self.query_one("#picker-name", Input).value = event.path.name
        else:
            self.dismiss(event.path)

    @on(DirectoryTree.DirectorySelected)
    def opened(self, event: DirectoryTree.DirectorySelected) -> None:
        self.query_one("#picker-path", Input).value = str(event.path)

    @on(Input.Submitted, "#picker-name")
    @work
    async def accept(self) -> None:
        p = Path(clean_path(self.query_one("#picker-path", Input).value)).absolute()
        if not p.is_dir():
            self.notify("That folder doesn't exist.", severity="error")
            return
        if self.mode == "save":
            name = self.query_one("#picker-name", Input).value.strip()
            if not name or name in (".", "..") or "/" in name or "\\" in name:
                self.notify("Type a file name (the folder goes in the box above).", severity="error")
                return
            p = p / (name if Path(name).suffix.lower() in self.extensions else name + ".txt")
            if p.exists() and await self.app.push_screen_wait(Confirm(
                    "Replace this file?", f"`{p.name}` already exists there.",
                    [("Replace it", "yes", "warning"), ("Keep it", "no", "default")])) != "yes":
                return
        self.dismiss(p)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        {"ok": self.accept, "up": self.action_up, "cancel": self.action_cancel}[event.button.name]()

    def action_up(self) -> None:
        cur = Path(self.query_one(PickerTree).path)
        if cur.parent != cur:
            self._go(cur.parent)

    def action_cancel(self) -> None:
        self.dismiss(None)


class FileList(ModalScreen[None]):
    """What a folder scan found. Only for looking at."""
    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self, scan: Scan, skip_done: bool):
        super().__init__()
        self.scan, self.skip_done = scan, skip_done

    def compose(self) -> ComposeResult:
        todo = self.scan.todo(self.skip_done)
        total = media.fmt_duration(sum(i.info.duration for i in todo))
        with Vertical(id="picker"):
            yield Label(f"{len(todo)} files to process, in this order  ({total} in total)", id="dialog-title")
            yield DataTable(id="files", cursor_type="row", zebra_stripes=True)
            with Horizontal(id="dialog-buttons"):
                yield Button("Close", variant="primary", name="close")

    def on_mount(self) -> None:
        t = self.query_one(DataTable)
        t.add_columns("", "File", "Length", "")
        todo = self.scan.todo(self.skip_done)
        for n, i in enumerate(todo, 1):
            t.add_row(str(n), Text(str(i.rel)), media.fmt_duration(i.info.duration), "")
        left_out = [(i.rel, media.fmt_duration(i.info.duration), "already has English subtitles")
                    for i in self.scan.items if i not in todo] + [(rel, "", why) for rel, why in self.scan.skipped]
        for rel, length, why in left_out:
            t.add_row("–", Text(str(rel), "dim"), Text(length, "dim"), Text(f"skipped: {why}", "dim"))
        t.focus()

    def on_button_pressed(self) -> None:
        self.action_close()

    def action_close(self) -> None:
        self.dismiss(None)


# ======================================================================== AI services

class ServiceSetup(ModalScreen[Service | None]):
    """Set up an online (or other) AI service, step by step."""
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, purpose: str, current: Service | None):
        super().__init__()
        self.purpose, self.current = purpose, current
        self.presets = PRESETS[purpose]
        self.preset = current.preset if current else next(iter(self.presets))

    def compose(self) -> ComposeResult:
        what = "the translation" if self.purpose == "translate" else "speech recognition"
        cur, p = self.current, self.presets[self.preset]
        with Vertical(id="service"):
            yield Label(f"Use an AI service for {what}", id="dialog-title")
            with VerticalScroll(id="service-form"):
                yield Select([(v.label, k) for k, v in self.presets.items()], value=self.preset, allow_blank=False,
                             id="sv-preset")
                yield Markdown(p.guide, id="sv-guide")
                yield Label("Address", classes="field")
                yield Input(cur.url if cur else p.url, id="sv-url", placeholder="https://.../v1")
                yield Label("API key", classes="field")
                yield Input(password=True, id="sv-key")
                yield Checkbox("Remember the key on this computer (in a file only you can read)", True, id="sv-remember")
                yield Label("Model", classes="field")
                yield Input(cur.model if cur else p.model, id="sv-model",
                            placeholder="Type a name, or press Check connection to list them")
                yield Select([], id="sv-models", prompt="Choose from the list...", classes="hidden")
            yield Static("", id="sv-status")
            with Horizontal(id="dialog-buttons"):
                yield Button("Check connection", name="check")
                yield Button("Use this", variant="primary", name="ok")
                yield Button("Cancel", name="cancel")

    def on_mount(self) -> None:
        self._show_key()
        self._say_default()
        self.query_one("#sv-preset").focus()

    def _value(self, name: str) -> str:
        return self.query_one(f"#sv-{name}", Input).value.strip()

    def _url(self) -> str:
        return services.clean_url(self._value("url"), self.presets[self.preset].kind)

    def _show_key(self) -> None:
        """Fill in a key we already have for this address, or say where we'd look for one."""
        url, p = self._url(), self.presets[self.preset]
        box = self.query_one("#sv-key", Input)
        box.value = services.find_key(self.purpose, self.preset, url) if url else ""
        box.placeholder = "Not needed" if self.preset == "ollama" else \
            f"Paste it here (or set {p.env} before starting JPEN Scribe)"
        if services.is_saved(url):
            self.query_one("#sv-remember", Checkbox).value = True

    def _say(self, text: str, style: str = "dim") -> None:
        self.query_one("#sv-status", Static).update(Text(text, style))

    def _say_default(self) -> None:
        sent = "The transcript, your notes and the file's name are" if self.purpose == "translate" else "The audio is"
        self._say(f"{sent} sent to the address above. Everything else stays on this computer.")

    @on(Select.Changed, "#sv-preset")
    def preset_changed(self, event: Select.Changed) -> None:
        if event.value == self.preset:
            return
        self.preset = event.value
        p = self.presets[self.preset]
        self.query_one("#sv-guide", Markdown).update(p.guide)
        self.query_one("#sv-url", Input).value = p.url
        self.query_one("#sv-model", Input).value = p.model
        self.query_one("#sv-models").add_class("hidden")
        self._say_default()

    @on(Input.Changed, "#sv-url")
    def url_changed(self) -> None:
        self._show_key()

    @on(Select.Changed, "#sv-models")
    def model_chosen(self, event: Select.Changed) -> None:
        if isinstance(event.value, str):
            self.query_one("#sv-model", Input).value = event.value

    def _service(self, need_model: bool) -> Service | None:
        url, key, model = self._url(), self._value("key"), self._value("model")
        problem = "Fill in the address first." if not url else \
            "Choose a model first. Check connection lists them." if need_model and not model else ""
        if problem:
            self._say(problem, "yellow")
            return None
        return Service(self.purpose, self.preset, url, model, key)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        name = event.button.name
        if name == "cancel":
            self.dismiss(None)
        elif name == "check" and (s := self._service(False)):
            self._say(f"Asking {s.host}...")
            self.check(s)
        elif name == "ok" and (s := self._service(True)):
            keep = self.query_one("#sv-remember", Checkbox).value and s.key != os.environ.get(self.presets[s.preset].env)
            services.store_key(s.url, s.key, keep)
            self.dismiss(s)

    @work(thread=True, exclusive=True, group="check")
    def check(self, s: Service) -> None:
        """List the models, then try the chosen one."""
        names, listed = [], True
        try:
            try:
                names = services.list_models(s)
            except ScribeError as e:
                if e.fatal and "key" in e.message or not s.model:
                    raise
                listed = False  # some services don't offer a list; the model itself may still work
            self.app.call_from_thread(self._show_models, names)
            if not s.model:
                text = "✓ Connected. Choose a model from the list above, then check again to try it." if names \
                    else "Connected, but no models were listed. Type the model's name."
            elif names and s.model not in names and self.preset != "custom":
                raise ScribeError(f"{s.host} doesn't list a model called '{s.model}'.", "Choose one from the list.")
            else:
                answer = services.test(s)
                text = f"✓ {s.model} works." + (f" It translated おはようございます as “{answer}”" if answer else "")
                text += "" if listed else " (This service doesn't list its models.)"
            if s.key and s.url.startswith("http://") and not s.is_local:
                text += " Note: this address isn't encrypted (http), so the key can be read along the way."
            self.app.call_from_thread(self._say, text, "green")
        except ScribeError as e:
            self.app.call_from_thread(self._say, f"{e.message} {e.hint}".strip(), "red")
        except Exception as e:
            log.exception("service check failed")
            self.app.call_from_thread(self._say, f"That didn't work: {type(e).__name__}: {e}", "red")

    def _show_models(self, names: list[str]) -> None:
        sel = self.query_one("#sv-models", Select)
        sel.set_options([(n, n) for n in names])
        sel.set_class(not names, "hidden")
        if self._value("model") in names:
            sel.value = self._value("model")

    def action_cancel(self) -> None:
        self.dismiss(None)
