"""Turn timed transcript pieces into subtitle lines, polish timing, write SRT."""

import os
from dataclasses import asdict, dataclass
from pathlib import Path

from .speech import Token

SENTENCE_END = "。！？!?…♪"
CLOSERS = "」』）)】〉》\"'"
SOFT_BREAKS = "、，,　 "
TRAILING = SENTENCE_END + CLOSERS + "、，,"  # punctuation that belongs at the end of a line, never the start
MAX_CHARS = 30         # Japanese characters per subtitle
BREAK_PAUSE = 0.7      # a pause this long inside a piece starts a new subtitle


@dataclass
class Line:
    start: float
    end: float
    ja: str
    en: str = ""
    flag: str = ""     # "✎" Japanese corrected by the translator, "!" problem

    def to_dict(self) -> dict:
        return asdict(self)


def _char_times(text: str, tokens: list[Token]) -> tuple[list[tuple[float, float] | None], list[int]]:
    """Map aligner tokens back onto the original text (which still has its punctuation).
    Returns per-character (start, end) times and per-character token numbers (-1 = not a word)."""
    times: list[tuple[float, float] | None] = [None] * len(text)
    tok_id = [-1] * len(text)
    cursor = 0
    for n, (tok, s, e) in enumerate(tokens):
        tok = tok.strip()
        if not tok:
            continue
        idx = text.find(tok, cursor)
        if idx < 0 or idx - cursor > 40:  # not found nearby: skip rather than jump far ahead
            continue
        for k in range(idx, idx + len(tok)):
            times[k], tok_id[k] = (s, e), n
        cursor = idx + len(tok)
    # make times non-decreasing so a stray bad token can't send a line backwards
    last = 0.0
    for k, t in enumerate(times):
        if t:
            s = max(t[0], last)
            times[k] = (s, max(s, t[1]))
            last = s
    return times, tok_id


def _word_at(text: str, tok_id: list[int], k: int) -> str:
    """The aligner word that starts at character k ('' if none)."""
    if k >= len(text) or tok_id[k] < 0:
        return ""
    e = k
    while e < len(text) and tok_id[e] == tok_id[k]:
        e += 1
    return text[k:e]


def _split_points(text: str, times: list, tok_id: list[int]) -> list[tuple[int, int]]:
    """Split a piece into sentence-ish spans [a, b)."""
    spans, a, k = [], 0, 0
    n = len(text)
    while k < n:
        ch = text[k]
        cut = None
        if ch in SENTENCE_END:
            cut = k + 1
            while cut < n and (text[cut] in SENTENCE_END or text[cut] in CLOSERS):
                cut += 1
        elif times[k] and k + 1 < n:
            nxt = next((t for t in times[k + 1:] if t), None)
            if nxt and nxt[0] - times[k][1] >= BREAK_PAUSE and _word_at(text, tok_id, k + 1) not in PARTICLES:
                cut = k + 1
                while cut < n and text[cut] in TRAILING:  # keep 「、」 etc. with the words before the pause
                    cut += 1
        if cut:
            spans.append((a, cut))
            a = k = cut
        else:
            k += 1
    if a < n:
        spans.append((a, n))
    return spans


PARTICLES = set("はがをにでともへやの") | {"から", "まで", "けど", "けれど", "けれども", "ので", "のに", "って", "より", "ても", "たら", "ながら"}


def _split_long(text: str, a: int, b: int, times: list, tok_id: list[int]) -> list[tuple[int, int]]:
    """Split an over-long subtitle near its middle, at the most natural place available:
    a comma, then a short pause, then just after a particle, then any word boundary. Never inside a word."""
    if b - a <= MAX_CHARS:
        return [(a, b)]
    mid = (a + b) // 2
    best, best_score = None, None
    for k in range(a + 4, b - 4):  # candidate: cut between k and k+1
        dist = abs(k + 1 - mid)
        if _word_at(text, tok_id, k + 1) in PARTICLES:  # never start a subtitle with a particle (「感覚的に|は」)
            continue
        if text[k + 1] in TRAILING:  # or with a comma / closing bracket
            continue
        if text[k] in SOFT_BREAKS:
            score = dist
        elif tok_id[k] != tok_id[k + 1] or tok_id[k] == -1:
            score = dist + 16
            if times[k] and times[k + 1] and times[k + 1][0] - times[k][1] > 0.25:
                score = dist + 4
            elif tok_id[k] >= 0:
                j = k
                while j > a and tok_id[j - 1] == tok_id[k]:
                    j -= 1
                if text[j:k + 1] in PARTICLES:
                    score = dist + 8
        else:
            continue
        if best_score is None or score < best_score:
            best, best_score = k + 1, score
    if best is None:
        best = mid
    return _split_long(text, a, best, times, tok_id) + _split_long(text, best, b, times, tok_id)


def _is_blank(s: str) -> bool:
    return not s.strip(SENTENCE_END + CLOSERS + SOFT_BREAKS + "「『（(・~〜ー-")


def build_lines(segments: list[tuple[float, float]], texts: list[str],
                alignments: list[list[Token] | None]) -> list[Line]:
    lines: list[Line] = []
    for (seg_s, seg_e), text, tokens in zip(segments, texts, alignments):
        text = text.strip()
        if not text:
            continue
        times, tok_id = _char_times(text, tokens or [])
        spans = []
        for a, b in _split_points(text, times, tok_id):
            spans += _split_long(text, a, b, times, tok_id)
        for a, b in spans:
            piece = text[a:b].strip()
            if _is_blank(piece):
                continue
            known = [t for t in times[a:b] if t]
            if known:
                s, e = known[0][0], max(t[1] for t in known)
            else:  # no timing for this bit: estimate from its position in the piece
                dur = seg_e - seg_s
                s, e = seg_s + dur * a / len(text), seg_s + dur * b / len(text)
            lines.append(Line(round(s, 3), round(max(e, s + 0.2), 3), piece))
    return _merge_tiny(lines)


def _merge_tiny(lines: list[Line]) -> list[Line]:
    """Glue very short flashes (a lone 'はい', a stray particle) onto a neighbouring line."""
    out: list[Line] = []
    for ln in lines:
        prev = out[-1] if out else None
        gap = ln.start - prev.end if prev else 99
        fits = prev is not None and len(prev.ja) + len(ln.ja) <= MAX_CHARS
        brief = prev is not None and (prev.end - prev.start < 0.6 or ln.end - ln.start < 0.6)
        stub = prev is not None and (len(prev.ja.strip(SENTENCE_END + SOFT_BREAKS)) <= 2
                                     or len(ln.ja.strip(SENTENCE_END + SOFT_BREAKS)) <= 2)
        if fits and ((gap < 0.25 and brief) or (gap < 1.5 and stub and prev.ja[-1:] not in SENTENCE_END)):
            prev.ja = prev.ja + ln.ja
            prev.end = max(prev.end, ln.end)
        else:
            out.append(Line(ln.start, ln.end, ln.ja, ln.en, ln.flag))
    return out


def polish_timing(lines: list[Line], duration: float, lead: float = 0.12, tail: float = 0.4,
                  min_dur: float = 1.0, cps: float = 17.0, gap: float = 0.08, max_extra: float = 2.5) -> list[Line]:
    """Comfortable display times: a little lead-in, linger after speech, enough time to read the English.
    Never moves a line's start later than the speech and never overlaps the next line."""
    raw = [(ln.start, ln.end) for ln in lines]
    out: list[Line] = []
    for i, ln in enumerate(lines):
        s, e = raw[i]
        prev_end = raw[i - 1][1] if i else 0.0
        start = max(s - lead, min(s, prev_end + gap), 0.0)
        next_start = raw[i + 1][0] - lead if i + 1 < len(raw) else duration
        read = len(ln.en) / cps if ln.en else 0
        want = max(e + tail, start + min_dur, start + read)
        want = min(want, e + tail + max_extra)
        limit = next_start - gap
        end = min(want, limit) if limit > e else max(limit, start + 0.3)
        end = max(end, start + 0.3)
        out.append(Line(round(start, 3), round(min(end, duration), 3), ln.ja, ln.en, ln.flag))
    return out


def _ts(t: float) -> str:
    ms = int(round(max(t, 0) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(lines: list[Line], path: Path, field: str) -> None:
    blocks = []
    for ln in lines:
        text = (getattr(ln, field) or "").strip()
        if not text:
            continue
        blocks.append(f"{len(blocks) + 1}\n{_ts(ln.start)} --> {_ts(ln.end)}\n{text}\n")
    tmp = path.with_name(path.name + ".part")
    tmp.write_text("\n".join(blocks), encoding="utf-8-sig", newline="\n")
    os.replace(tmp, path)
