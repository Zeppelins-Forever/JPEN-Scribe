"""The opinionated part: which models and settings to use for what.

To add a better model later, add an entry to SPEECH_MODELS or TRANSLATOR_MODELS.
Speech models need a backend that speech.py knows ("qwen" or "whisper");
translator models are anything LM Studio can download by key.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ContentType:
    key: str
    label: str
    speech_model: str          # recommended speech model key
    vad_threshold: float       # lower = more sensitive (catches whispers, but more noise)
    min_silence_ms: int        # pause length that separates two bits of speech
    min_speech_ms: int         # shorter blips are ignored
    style: str                 # translation guidance sent to the LLM
    help: str


CONTENT_TYPES: dict[str, ContentType] = {
    c.key: c
    for c in [
        ContentType(
            "interview", "Interview / talk / podcast", "qwen3-asr-1.7b", 0.5, 400, 250,
            "This is an interview, talk show, or podcast. Use clear, natural, conversational English. "
            "Keep each speaker's level of politeness (a polite guest stays polite, a casual host stays casual). "
            "Translate titles and names accurately and consistently.",
            "Clear speech, often two or more people. Accuracy on names and terms matters most.",
        ),
        ContentType(
            "asmr", "ASMR / drama / roleplay", "anime-whisper", 0.3, 700, 150,
            "This is ASMR or an audio drama/roleplay, usually one character speaking softly and directly to the "
            "listener ('you'). Keep the intimate, gentle, character-driven tone; keep endearments and verbal tics "
            "that matter for the character. Render breaths, giggles and similar sounds briefly in parentheses only "
            "when they carry meaning, e.g. (giggles). Keep lines short and soft.",
            "Whispering, soft or acted voices, lots of quiet. Uses more sensitive speech detection.",
        ),
        ContentType(
            "stream", "Livestream / gaming / chat", "qwen3-asr-1.7b", 0.45, 300, 200,
            "This is a livestream (often gaming or chatting with viewers). Use casual, lively English that sounds like "
            "a real streamer: reactions, jokes and slang. When the streamer reads or answers chat messages, make that "
            "clear (e.g. 'Someone says...'). Keep in-jokes and memes; don't over-explain them.",
            "Fast, casual speech, background music or game sound, reactions and chat-reading.",
        ),
        ContentType(
            "general", "Other / mixed", "qwen3-asr-1.7b", 0.5, 350, 250,
            "Translate into natural, idiomatic English that matches the tone of the original.",
            "A safe middle ground when nothing else fits.",
        ),
    ]
}


@dataclass(frozen=True)
class SpeechModel:
    key: str
    label: str
    repo: str
    backend: str         # "qwen" or "whisper"
    vram_gb: float       # rough GPU memory needed (the timing model is loaded afterwards, separately)
    download_gb: float
    max_segment_s: float  # longest piece of audio fed in at once
    help: str


SPEECH_MODELS: dict[str, SpeechModel] = {
    m.key: m
    for m in [
        SpeechModel(
            "qwen3-asr-1.7b", "Qwen3-ASR 1.7B", "Qwen/Qwen3-ASR-1.7B", "qwen", 6.0, 4.7, 40,
            "Most accurate general Japanese model right now. Best for interviews, livestreams, several speakers "
            "and noisy audio.",
        ),
        SpeechModel(
            "anime-whisper", "anime-whisper", "litagin/anime-whisper", "whisper", 3.5, 3.1, 28,
            "Whisper fine-tuned on acted anime/game voices. Best for ASMR, whispering, emotional or acted speech "
            "and non-verbal sounds. Weaker on news-style talk and unusual names.",
        ),
        SpeechModel(
            "whisper-large-v3", "Whisper large-v3", "openai/whisper-large-v3", "whisper", 4.5, 3.1, 28,
            "OpenAI's classic. A good second opinion, and often better at proper nouns and mixed Japanese/English.",
        ),
        SpeechModel(
            "qwen3-asr-0.6b", "Qwen3-ASR 0.6B (lite)", "Qwen/Qwen3-ASR-0.6B", "qwen", 3.0, 1.9, 40,
            "Smaller, faster Qwen. For machines without a capable GPU; a little less accurate.",
        ),
    ]
}

ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"
ALIGNER_VRAM_GB = 2.5
ALIGNER_DOWNLOAD_GB = 1.8


@dataclass(frozen=True)
class TranslatorModel:
    key: str             # LM Studio catalog key
    label: str
    download_gb: float
    help: str


TRANSLATOR_MODELS: dict[str, TranslatorModel] = {
    m.key: m
    for m in [
        TranslatorModel(
            "google/gemma-4-31b", "Gemma 4 31B", 19.0,
            "Best quality here. Strong Japanese, follows style instructions well. Needs a 24 GB GPU to run fully "
            "on the GPU.",
        ),
        TranslatorModel(
            "qwen/qwen3.6-27b", "Qwen 3.6 27B", 16.1,
            "Excellent Japanese understanding. It 'thinks' before answering, so it is slower; sometimes better on "
            "tricky slang.",
        ),
        TranslatorModel(
            "google/gemma-4-26b-a4b", "Gemma 4 26B-A4B (fast MoE)", 15.6,
            "Close to the 31B in quality but much faster. Only a small part of it works at a time, so it stays "
            "usable even when it spills into system RAM on 8-12 GB GPUs.",
        ),
        TranslatorModel(
            "google/gemma-4-12b-qat", "Gemma 4 12B", 7.4,
            "For 8-12 GB GPUs. Good, but misses more nuance than the larger models.",
        ),
    ]
}

CONTEXT_TOKENS = 8192  # translator context window: plenty for our batches, and leaves room on a 24 GB GPU for 31B


def recommended_translator(gpu_gb: float) -> str:
    if gpu_gb >= 21:
        return "google/gemma-4-31b"
    if gpu_gb >= 15:
        return "google/gemma-4-26b-a4b"
    return "google/gemma-4-12b-qat"


HELP = {
    "path": (
        "## Audio or video file\n"
        "Any format ffmpeg can read: mp3, m4a, flac, wav, opus, mp4, mkv, webm...\n\n"
        "Only the **audio** is used. Your file is never changed: the subtitles are saved next to it as "
        "`Name.en.srt` and `Name.ja.srt`, which most players load automatically.\n\n"
        "Tip: you can drag a file onto the terminal window to paste its path."
    ),
    "folder": (
        "## A whole folder\n"
        "Every audio and video file in the folder is processed with the same settings and notes, one after another. "
        "Once it's running it never stops to ask anything, so you can leave it alone. A file that can't be processed, or "
        "has no speech, doesn't hold up the rest.\n\n"
        "**View list** shows exactly which files will be done, in what order, and what is skipped and why.\n\n"
        "- **Include the folders inside it**: also look in subfolders.\n"
        "- **Skip files that already have English subtitles**: leaves finished files alone, so you can stop at any time "
        "and carry on later by pressing Start again.\n\n"
        "The two review steps aren't offered here, since they would wait for you at every file. To check the AI's "
        "notes afterwards, tick *Save the AI's notes to a text file*."
    ),
    "track": (
        "## Audio track\nThis file has more than one audio track. Pick the Japanese one."
    ),
    "content": (
        "## What kind of audio is it?\n"
        "This picks the recommended speech model, how sensitive speech detection is, and the tone of the "
        "translation.\n\n"
        + "\n".join(f"- **{c.label}**: {c.help}" for c in CONTENT_TYPES.values())
    ),
    "notes": (
        "## Notes for the AI\n"
        "Optional, but the single best way to improve quality. Mention names and how to spell them in English, "
        "who is speaking, and what it's about.\n\n"
        "Example: `Host: 田中 (Tanaka). Guest: voice actress 佐藤みき (Miki Sato). Topic: her new anime role.`\n\n"
        "Type them in the box, pick a **text, Markdown or HTML file**, or do both (the typed notes come first). A file "
        "is handy for longer notes or ones you reuse, such as a character list for a series. It's read again each "
        "time you press Start, so you can keep editing it.\n\n"
        "The file's name is passed on automatically, so there's no need to repeat it.\n\n"
        "Keep it to the essentials: there's room for 6,000 characters, and each Japanese character counts as three."
    ),
    "save-notes": (
        "## Save the AI's notes\n"
        "Keeps the summary, speaker list and glossary the AI wrote, as `Name.notes.txt` next to your file. If you pick "
        "a folder instead, the names also say which folder each file came from, so none overwrite each other.\n\n"
        "If you check the notes before translating, your changes are included. You can also save a copy by hand from that "
        "screen, under any name.\n\n"
        "A saved file works as a *notes file* for the next recording. (The file name in it is left out then.)"
    ),
    "service-speech": (
        "## Speech recognition by a service\n"
        "**{model}** at **{host}** turns the speech into Japanese text. The audio is cut into short pieces and sent "
        "there; nothing else is.\n\n"
        "Finding the speech and timing the subtitles still happen on this computer, because these services don't give "
        "word timings that are good enough. That needs about 1.8 GB of downloads and works without a GPU.\n\n"
        "For whispered or acted voices, also try the built-in *anime-whisper*, which was made for them."
    ),
    "service-translate": (
        "## Translation by a service\n"
        "**{model}** at **{host}** reads the transcript and translates it. The Japanese text, your notes and the file's "
        "name are sent there; the audio isn't. LM Studio isn't needed.\n\n"
        "Online services usually charge by use, and some refuse adult or violent content. Lines a service won't "
        "translate are marked with **!**."
    ),
    "review_notes": (
        "## Check the AI's notes\n"
        "Before translating, the AI reads the whole transcript and writes a summary, a speaker list and a glossary. "
        "The file's name is at the top, since it can be a clue too; correct or remove it if it's misleading. "
        "This lets you fix names or terms first, so they're right everywhere. Takes a minute; recommended."
    ),
    "review_lines": (
        "## Review the translation\n"
        "Shows Japanese and English side by side before saving, so you can fix any line. Lines the AI corrected "
        "in the Japanese transcript are marked with ✎."
    ),
    "honorifics": (
        "## Honorifics\n"
        "On: keep -san, -chan, -kun, -sama, senpai, as most fan translations do.\n\n"
        "Off: translate them naturally (Mr./Ms., first names), as official localisations usually do."
    ),
    "think": (
        "## Let the translator think\n"
        "Many current models (Gemma 4, Qwen 3.6) can reason privately before they answer. For translation this "
        "can help with ambiguous lines, jokes and who-is-talking-to-whom, but it makes translating "
        "**several times slower**.\n\n"
        "The 'read for context' step always thinks; this switch only affects the line-by-line translation. "
        "If a model keeps thinking past the room it has (Qwen 3.6 tends to), JPEN Scribe switches thinking off "
        "for the rest of that job automatically.\n\n"
        "Tip: press **A** while a job runs to watch the thinking and answers live."
    ),
    "mkv": (
        "## MKV for audio files\n"
        "Builds `Name.mkv` with the cover art as a still picture, the original audio (not re-encoded) and both "
        "subtitle tracks, with English on by default. Uses a black picture if there's no cover art."
    ),
    "embed": (
        "## Embed into a video copy\n"
        "Saves `Name.subbed.mkv`: your video and audio copied as-is (no quality loss, fast) plus both subtitle "
        "tracks, English on by default. The separate .srt files are still saved."
    ),
    "lmurl": (
        "## LM Studio address\n"
        "Where the translation model runs. Leave as `http://localhost:1234` to use LM Studio / llmster on this "
        "computer. You can point it at another PC on your network (e.g. `http://192.168.1.20:1234`) to let a "
        "laptop use a desktop's GPU; on a remote machine the model must already be downloaded."
    ),
}
