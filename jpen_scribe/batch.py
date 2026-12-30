"""Process a whole folder: find the files that can be done, then run them one after another, unattended."""

import hashlib
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from . import media, speech
from .errors import Cancelled, NoSpeech, ScribeError
from .media import MEDIA_EXT, MediaInfo
from .pipeline import JobSettings, JobUI, run_job

log = logging.getLogger(__name__)
GIVE_UP_AFTER = 3  # the same problem this many files in a row means it isn't about the files


@dataclass
class Item:
    info: MediaInfo
    rel: Path   # path inside the chosen folder
    done: bool  # already has English subtitles


@dataclass
class Scan:
    folder: Path
    items: list[Item] = field(default_factory=list)
    skipped: list[tuple[Path, str]] = field(default_factory=list)  # media files that can't be processed, and why

    def todo(self, skip_done: bool) -> list[Item]:
        return [i for i in self.items if not (skip_done and i.done)]


def _natural(path: Path) -> list:
    """Sort key: folder by folder, alphabetically, with 2 before 10."""
    return [[(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", part.casefold()) if t]
            for part in path.parts]


def _walk(folder: Path, recursive: bool) -> list[Path]:
    found = []
    for root, dirs, files in os.walk(folder):  # doesn't follow links to folders, so it can't loop
        dirs[:] = [d for d in dirs if recursive and not d.startswith(".")]
        found += [Path(root, f) for f in files if Path(f).suffix.lower() in MEDIA_EXT and not f.startswith(".")]
    return sorted(found, key=lambda p: _natural(p.relative_to(folder)))


def _leave_out(files: list[Path]) -> dict[Path, str]:
    """Files made by JPEN Scribe itself, and files whose subtitles would overwrite another file's."""
    out: dict[Path, str] = {}
    groups: dict[Path, list[Path]] = {}
    for p in files:
        if p.stem.lower().endswith((".subbed", ".part")):
            out[p] = "made by JPEN Scribe"
        else:
            groups.setdefault(p.with_suffix(""), []).append(p)
    for same in groups.values():  # e.g. Song.mp3 and Song.mkv would both write Song.en.srt
        same.sort(key=lambda p: p.suffix.lower() == ".mkv")  # an .mkv beside another file is most likely our own output
        for p in same[1:]:
            out[p] = f"same name as {same[0].name}"
    return out


def scan(folder: Path, recursive: bool, progress: Callable[[int, int], None] = lambda n, total: None,
         cancelled: Callable[[], bool] = lambda: False) -> Scan:
    result = Scan(folder)
    files = _walk(folder, recursive)
    left_out = _leave_out(files)

    def look(p: Path):
        if p in left_out:
            return left_out[p]
        if cancelled():
            return ""
        try:
            return media.probe(p)
        except ScribeError as e:
            return e.message
        except Exception as e:  # one odd file must never stop the rest
            log.warning("couldn't check %s: %s", p, e)
            return "couldn't be read"

    with ThreadPoolExecutor(8) as pool:
        for n, (p, got) in enumerate(zip(files, pool.map(look, files)), 1):
            rel = p.relative_to(folder)
            if isinstance(got, MediaInfo):
                result.items.append(Item(got, rel, Path(f"{p.with_suffix('')}.en.srt").exists()))
            else:
                result.skipped.append((rel, got))
            progress(n, len(files))
    if cancelled():
        raise Cancelled()
    return result


def notes_path(source: Path, folder: Path | None = None, root: Path | None = None) -> Path:
    """Where the AI's notes for `source` go: next to it, or in `folder` under a name that says which file it was
    (many albums have a "01.mp3"). `root` is the folder being processed, if any."""
    if not folder:
        return source.with_name(f"{source.stem}.notes.txt")
    parts = source.relative_to(root.parent).parts[:-1] if root else (source.parent.name,)
    name = " - ".join([p for p in parts if p] + [source.stem])
    if len(name.encode()) > 220:  # most systems allow 255 bytes; keep the end, plus a mark so it's still unique
        name = f"{hashlib.sha1(name.encode()).hexdigest()[:6]} {name.encode()[-200:].decode(errors='ignore')}"
    return folder / f"{name}.notes.txt"


class BatchUI(JobUI, Protocol):
    def file_state(self, n: int, state: str, note: str = "") -> None: ...  # see run_batch
    def stop_after_file(self) -> bool: ...
    warning: str  # the last thing passed to warn(), if any


def run_batch(items: list[Item], settings: Callable[[Item], JobSettings], ui: BatchUI) -> None:
    """Run every item. States: "in progress", then "complete", "no speech" or "failed"; items never reached keep
    "in queue". A problem with one file doesn't stop the others. Raises Cancelled, or ScribeError if it's no use going on."""
    last_error, in_a_row = "", 0
    for n, item in enumerate(items):
        if ui.cancelled() or ui.stop_after_file():
            raise Cancelled()
        ui.file_state(n, "in progress")
        ui.warning = ""
        problem: ScribeError | None = None
        try:
            run_job(settings(item), item.info, ui)
            ui.file_state(n, "complete", ui.warning)
        except Cancelled:
            ui.file_state(n, "in queue", "stopped; will pick up from here next time")
            raise
        except NoSpeech as e:
            ui.file_state(n, "no speech", e.message)
        except ScribeError as e:
            problem = ScribeError(e.message, e.hint, e.fatal)  # a copy: the original keeps the models in memory
        except Exception as e:
            log.exception("unexpected error in %s", item.info.path)
            problem = ScribeError(f"Unexpected error: {type(e).__name__}: {e}", "Details are in the log file.")
        if not problem:
            last_error, in_a_row = "", 0
            continue
        log.warning("%s failed: %s", item.info.path, problem)
        ui.file_state(n, "failed", f"{problem.message} {problem.hint}".strip())
        speech.free_memory()
        in_a_row = in_a_row + 1 if problem.message == last_error else 1
        last_error = problem.message
        if n + 1 < len(items) and (problem.fatal or in_a_row >= GIVE_UP_AFTER):
            raise ScribeError(f"Stopped early: {problem.message}",
                              problem.hint or f"The same problem came up {in_a_row} times in a row.", problem.fatal)
