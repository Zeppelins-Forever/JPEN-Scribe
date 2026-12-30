"""The user's own notes for the AI: typed text, a text / Markdown / HTML file, or both."""

import os
import re
from html.parser import HTMLParser
from pathlib import Path

from .errors import ScribeError

NOTES_EXT = {".txt", ".text", ".md", ".markdown", ".html", ".htm", ".xhtml", ".rst", ".org", ".csv", ".tsv", ".json",
             ".yaml", ".yml"}  # what the file picker lists; any other plain-text file works too
MAX_BYTES = 2_000_000
# The notes are part of every request, and must leave room in the 8k context for the subtitles and the reply.
MAX_TOKENS = 2000

# Heads the part of the AI's notes that JPEN Scribe fills in with the name of the file being processed.
FILE_NAME_HEADING = "# File name (may hint at the title, speaker or topic, or may mean nothing)"

_HTML_EXT = {".html", ".htm", ".xhtml"}
_NOT_TEXT_EXT = {".mht", ".mhtml"}  # look like text, but are really e-mail style archives
_NOT_TEXT_START = (b"%PDF", b"PK\x03\x04", b"{\\rtf", b"\xd0\xcf\x11\xe0")  # PDF, Word/ODF/EPUB, RTF, old Word
_BOMS = ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16"))


def estimate_tokens(text: str) -> int:
    """Rough token count, a little on the high side: one per Japanese character, one per three of anything else.
    (Measured with Gemma 4: about 0.8 and 3.5.)"""
    cjk = sum(1 for c in text if ord(c) > 0x2E7F)
    return cjk + (len(text) - cjk) // 3


def combine(text: str = "", file: str | Path | None = None) -> str:
    """Typed notes followed by the file's text; either can be empty. Raises ScribeError if there's a problem."""
    parts = [(text or "").strip(), read_file(file) if file else ""]
    notes = "\n\n".join(p for p in parts if p)
    tokens = estimate_tokens(notes)
    if tokens > MAX_TOKENS:
        raise ScribeError(
            f"The notes are too long, by about {(tokens - MAX_TOKENS) * 3:,} characters.",
            f"The AI re-reads them with every batch of lines, so there's only room for {MAX_TOKENS * 3:,} "
            "characters, and each Japanese character counts as three. Keep what helps most: names and spellings, who "
            "is speaking, and what it's about.")
    return notes


def read_file(file: str | Path) -> str:
    """The text of a notes file. HTML is turned into plain text; Markdown is kept as it is."""
    path = Path(os.path.expanduser(file))
    if not path.is_file():
        raise ScribeError(f"Notes file not found: {path}")
    try:
        if path.stat().st_size > MAX_BYTES:
            raise ScribeError(f"{path.name} is too big to be a notes file.", "Pick a text, Markdown or HTML file.")
        data = path.read_bytes()
    except OSError as e:
        raise ScribeError(f"Couldn't read {path.name}.", str(e)) from e
    text = _decode(data, path)
    if path.suffix.lower() in _HTML_EXT or re.match(r"\s*(<\?xml[^>]*>\s*)?<(!doctype\s+html|html)\b", text, re.I):
        text = html_to_text(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Notes saved from an earlier recording: that file's name would only mislead the AI about this one.
    text = re.sub(rf"(?m)^{re.escape(FILE_NAME_HEADING)}[ \t]*\n.*\n*", "", text).strip()
    if not text:
        raise ScribeError(f"{path.name} has no text in it.")
    return text


def _decode(data: bytes, path: Path) -> str:
    for bom, encoding in _BOMS:
        if data.startswith(bom):
            return data.decode(encoding, errors="replace")
    if data.startswith(_NOT_TEXT_START) or b"\0" in data or path.suffix.lower() in _NOT_TEXT_EXT:
        raise ScribeError(f"{path.name} isn't a plain-text file.",
                          "Save or export it as text (.txt), Markdown (.md) or HTML (.html) first.")
    declared = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", data[:4096], re.I)
    # cp932 is Shift-JIS, which older Japanese Windows programs still save.
    for encoding in ("utf-8", declared.group(1).decode() if declared else "utf-8", "cp932", "cp1252"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    raise ScribeError(f"Can't tell which text encoding {path.name} uses.", "Save it again as UTF-8.")


class _HTMLText(HTMLParser):
    """Keeps the text and the structure that carries meaning: headings, lists, table cells and furigana."""

    SKIP = {"script", "style", "title", "template", "noscript", "svg", "rp"}
    BLOCK = {"p", "div", "section", "article", "header", "footer", "main", "aside", "nav", "ul", "ol", "dl", "dt", "dd",
             "table", "tr", "caption", "blockquote", "pre", "hr", "figure", "figcaption", "details", "summary", "br"}
    HEADINGS = {f"h{n}": n for n in range(1, 7)}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skipping: list[str] = []
        self.row_started = False
        self.pre = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skipping.append(tag)
        if self.skipping:
            return
        if tag in self.HEADINGS:
            self.out.append("\n\n" + "#" * self.HEADINGS[tag] + " ")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag in ("td", "th"):
            if self.row_started:
                self.out.append(" | ")
            self.row_started = True
        elif tag == "rt":
            self.out.append("(")
        elif tag in self.BLOCK:
            self.out.append("\n\n" if tag == "p" else "\n")
        if tag == "tr":
            self.row_started = False
        elif tag == "pre":
            self.pre += 1

    def handle_startendtag(self, tag, attrs):
        if tag not in self.SKIP:  # <script/> has no end tag to wait for
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if self.skipping:
            if tag in self.skipping:
                del self.skipping[self.skipping.index(tag):]
            return
        if tag == "rt":
            self.out.append(")")
        elif tag in self.HEADINGS or tag in self.BLOCK:
            self.out.append("\n")
        if tag == "pre":
            self.pre = max(0, self.pre - 1)

    def handle_data(self, data):
        if not self.skipping:
            self.out.append(data if self.pre else re.sub(r"[ \t\r\n\f]+", " ", data))


def html_to_text(html: str) -> str:
    p = _HTMLText()
    p.feed(html)
    p.close()
    text = "".join(p.out).replace("\xa0", " ")
    lines = [re.sub(r" {2,}", " ", line).strip() for line in text.split("\n")]

    def kind(line: str) -> str:
        return "list" if line.startswith("- ") else "table" if " | " in line else ""

    out: list[str] = []
    gap = bullet = False
    for line in lines:
        if line == "-":  # <li><p>text</p></li>: the text is on a later line
            bullet = True
        elif not line:
            gap = True
        else:
            if bullet:
                line = "- " + line
            if gap and out and not (kind(line) and kind(line) == kind(out[-1])):  # no gaps inside lists and tables
                out.append("")
            out.append(line)
            gap = bullet = False
    return "\n".join(out)
