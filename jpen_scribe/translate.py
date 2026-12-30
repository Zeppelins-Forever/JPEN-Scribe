"""Two-pass, context-aware translation: read the whole transcript first, then translate in overlapping batches."""

import json
import logging
import time
from difflib import SequenceMatcher
from typing import Callable

from .catalog import ContentType
from .errors import Cancelled, ScribeError
from .llm import ChatClient, StreamFn, Truncated
from .subtitles import Line
from .usernotes import FILE_NAME_HEADING, estimate_tokens

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]

BATCH = 20        # lines translated per request
BEFORE = 8        # already-translated lines shown for continuity
AFTER = 5         # upcoming lines shown so sentences that continue can be translated well
PART_CHARS = 2500  # transcript size per request in the context pass (fits an 8k context with room to think)

# ---------------------------------------------------------------- pass 1: understand

NOTES_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "speakers": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "description": {"type": "string"}},
            "required": ["name", "description"]}},
        "glossary": {"type": "array", "items": {"type": "object", "properties": {
            "japanese": {"type": "string"}, "english": {"type": "string"}, "note": {"type": "string"}},
            "required": ["japanese", "english", "note"]}},
        "style_notes": {"type": "string"},
    },
    "required": ["summary", "speakers", "glossary", "style_notes"],
}

NOTES_SYSTEM = """You help a professional Japanese-to-English subtitle translator prepare.
You will read a machine transcript of Japanese audio (it may contain mis-heard words) and write notes in English:
- summary: what the recording is and what happens, 3-8 sentences.
- speakers: who speaks (names if stated, otherwise roles like "Host"), how they talk (polite, casual, playful...), and how they relate to each other / the listener.
- glossary: names of people, places, works, products, groups, recurring terms, nicknames and catchphrases, with the best English rendering (romanize Japanese names in Western order unless the user's notes say otherwise; use official English names where you know them). Include likely mis-hearings you can correct, with a note.
- style_notes: tone, register, running jokes, anything the translator must keep consistent.
Be accurate. Don't invent facts that aren't supported by the transcript or the user's notes."""


def _format_notes(n: dict, user_notes: str, file_name: str) -> str:
    parts = [FILE_NAME_HEADING, file_name, ""]
    if user_notes.strip():
        parts += ["# Notes from the user", user_notes.strip(), ""]
    parts += ["# Summary", n.get("summary", "").strip(), "", "# Speakers"]
    parts += [f"- {s.get('name', '?')}: {s.get('description', '')}" for s in n.get("speakers", [])] or ["- (unknown)"]
    parts += ["", "# Glossary (Japanese = English; note)"]
    for g in n.get("glossary", []):
        note = f"  ({g['note']})" if g.get("note") else ""
        parts.append(f"- {g.get('japanese', '')} = {g.get('english', '')}{note}")
    parts += ["", "# Style", n.get("style_notes", "").strip()]
    return "\n".join(parts).strip() + "\n"


def build_context(llm: ChatClient, model_id: str, lines: list[Line], ct: ContentType, user_notes: str, file_name: str,
                  progress: Progress, cancelled: Callable[[], bool], stream: StreamFn | None = None) -> str:
    transcript = "\n".join(ln.ja for ln in lines)
    # Long notes from the user take up room in every request, so read the transcript in smaller parts.
    part_chars = PART_CHARS - min(1000, max(0, estimate_tokens(user_notes) - 500))
    parts, cur = [], ""
    for row in transcript.splitlines():
        if len(cur) + len(row) > part_chars and cur:
            parts.append(cur)
            cur = ""
        cur += row + "\n"
    if cur:
        parts.append(cur)

    notes: dict = {}
    for i, part in enumerate(parts):
        if cancelled():
            raise Cancelled()
        progress(i / len(parts), f"Reading the transcript ({i + 1}/{len(parts)})")
        user = (f"Kind of recording: {ct.label}.\n"
                f"File name: {file_name}\n(It may hint at the title, speaker or topic, or may mean nothing. If it doesn't "
                "fit the transcript or the user's notes, ignore it.)\n")
        if user_notes.strip():
            user += f"Notes from the user (trust these):\n{user_notes.strip()}\n"
        if notes:
            user += ("\nYour notes so far (from earlier parts) - return an updated, complete version:\n"
                     + json.dumps(notes, ensure_ascii=False) + "\n")
        user += f"\nTranscript part {i + 1} of {len(parts)}:\n{part}"
        try:
            notes = _ask(llm, model_id, NOTES_SYSTEM, user, NOTES_SCHEMA, {"on": True, "misses": 0}, stream)
        except ValueError as e:  # notes are a bonus; carry on without this part rather than fail
            log.warning("context pass failed on part %d: %s", i + 1, e)
    progress(1.0, "Notes ready")
    return _format_notes(notes, user_notes, file_name)


# ---------------------------------------------------------------- pass 2: translate

LINES_SCHEMA = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "integer"}, "ja": {"type": "string"}, "en": {"type": "string"}},
        "required": ["id", "ja", "en"]}}},
    "required": ["lines"],
}


def _system(ct: ContentType, notes: str, honorifics: bool) -> str:
    hon = ("Keep Japanese honorifics attached to names (-san, -chan, -kun, -sama, -senpai/senpai, -sensei)."
           if honorifics else
           "Don't keep Japanese honorifics; express the same politeness/closeness naturally in English.")
    return f"""You are an expert Japanese-to-English subtitle translator. Your subtitles should read as if a skilled human translator wrote them: natural, idiomatic English that keeps the meaning, tone, personality and humour of the original.

{ct.style}

Rules:
- Each item is one subtitle shown on screen while it is spoken. Return exactly one English subtitle for every id you were asked for, in the same order.
- Translate the meaning, not the words. Japanese often leaves out the subject; work it out from context. A sentence may run over several subtitles: make each English subtitle read naturally in sequence, and you may move words between subtitles of the same sentence so the English flows.
- Keep subtitles short and easy to read (ideally under 80 characters). Drop meaningless fillers (えっと, あの, なんか) unless they matter for character; render hesitation lightly ("Um,").
- Render laughter or sounds only if meaningful, briefly in parentheses, e.g. (laughs).
- {hon}
- Use the glossary spellings consistently.
- The Japanese is a speech-recognition transcript and may contain mis-heard words. If one is clearly wrong from context, translate what was really said, and put the corrected Japanese in "ja". Otherwise copy the Japanese unchanged into "ja". Never add content that isn't there.
- Lines under "earlier" and "later" are context only; don't return them.

Notes about this recording:
{notes}"""


def translate_lines(llm: ChatClient, model_id: str, lines: list[Line], ct: ContentType, notes: str,
                    honorifics: bool, done: dict[str, dict], save: Callable[[], None],
                    progress: Progress, cancelled: Callable[[], bool], think: bool = True,
                    stream: StreamFn | None = None) -> None:
    """Fill in line.en (and corrected line.ja). `done` maps str(index) -> {"ja","en"} and allows resuming."""
    system = _system(ct, notes, honorifics)
    think_state = {"on": think, "misses": 0}
    todo = [i for i in range(len(lines)) if str(i) not in done]
    start, n_start = time.time(), len(todo)
    for b in range(0, len(todo), BATCH):
        if cancelled():
            raise Cancelled()
        ids = todo[b:b + BATCH]
        _translate_batch(llm, model_id, system, lines, ids, done, think_state, stream)
        save()
        left = len(todo) - (b + len(ids))
        rate = (time.time() - start) / (b + len(ids))
        progress((len(lines) - left) / len(lines),
                 f"Translated {len(lines) - left}/{len(lines)} lines · ~{_eta(rate * left)} left")
    for i, ln in enumerate(lines):
        r = done.get(str(i), {})
        ln.en = r.get("en", "").strip()
        fixed = r.get("ja", "").strip()
        if not ln.en:
            ln.flag = "!"
        elif fixed and fixed != ln.ja and _similar(fixed, ln.ja):
            ln.ja, ln.flag = fixed, "✎"
    log.info("translated %d lines in %.0fs", n_start, time.time() - start)


def _translate_batch(llm, model_id, system, lines, ids, done, think, stream, depth=0):
    first, last = ids[0], ids[-1]
    earlier = [{"ja": lines[i].ja, "en": done.get(str(i), {}).get("en", "")}
               for i in range(max(0, first - BEFORE), first)]
    later = [lines[i].ja for i in range(last + 1, min(len(lines), last + 1 + AFTER))]
    payload = {"earlier": earlier, "translate": [{"id": i, "ja": lines[i].ja} for i in ids], "later": later}
    user = ("Translate these subtitles. Reply with JSON {\"lines\": [{\"id\", \"ja\", \"en\"}, ...]} "
            "containing every id under \"translate\".\n\n" + json.dumps(payload, ensure_ascii=False, indent=1))
    try:
        got = _ask(llm, model_id, system, user, LINES_SCHEMA, think, stream)
        for item in got.get("lines", []):
            if isinstance(item, dict) and item.get("id") in ids and str(item.get("en", "")).strip():
                done[str(item["id"])] = {"ja": str(item.get("ja", "")), "en": str(item["en"])}
    except (ScribeError, Cancelled):
        raise
    except Exception as e:
        log.warning("batch %d-%d failed: %s", first, last, e)
    missing = [i for i in ids if str(i) not in done]
    if not missing:
        return
    if len(ids) > 1 and depth < 3:  # retry what's missing in smaller pieces
        half = max(1, len(missing) // 2)
        for chunk in (missing[:half], missing[half:]):
            if chunk:
                _translate_batch(llm, model_id, system, lines, chunk, done, think, stream, depth + 1)
    else:
        log.warning("giving up on lines %s", missing)


def _budget(llm: ChatClient, system: str, user: str) -> int:
    """Tokens left for the reply (thinking included) once the prompt is in the context window."""
    return min(llm.max_reply, max(1024, llm.context - estimate_tokens(system + user) - 64))


def _ask(llm: ChatClient, model_id: str, system: str, user: str, schema: dict, think: dict,
         stream: StreamFn | None) -> dict:
    """`think` is shared across calls: {"on": bool, "misses": int}. If a model's thinking keeps running past
    the token budget, thinking is switched off for the rest of the job instead of wasting minutes every batch."""
    budget = _budget(llm, system, user)
    try:
        return llm.chat_json(model_id, system, user, schema, max_tokens=budget, think=think["on"], stream=stream)
    except Truncated as e:
        if not think["on"]:
            raise
        think["misses"] += 1
        log.warning("thinking used up the reply budget (%s); retrying without thinking", e)
        msg = "Thinking ran out of room, so asking again without thinking..."
        if think["misses"] >= 2:
            think["on"] = False
            msg = "This model keeps thinking past the room it has, so the rest is translated without thinking."
            log.warning("turning thinking off for the rest of this job")
        if stream:
            stream("note", msg)
        return llm.chat_json(model_id, system, user, schema, max_tokens=budget, think=False, stream=stream)
    except ValueError as e:  # invalid JSON (rare with structured output): one more try
        log.warning("bad reply (%s); retrying once", e)
        return llm.chat_json(model_id, system, user, schema, max_tokens=budget, temperature=0.1,
                             think=think["on"], stream=stream)


def _similar(a: str, b: str) -> bool:
    return SequenceMatcher(None, a, b).ratio() >= 0.5


def _eta(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}m {sec % 60:02d}s" if sec >= 60 else f"{sec}s"
