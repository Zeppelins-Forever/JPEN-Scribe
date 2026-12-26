# JPEN Scribe

Turns Japanese audio or video into **Japanese and English subtitles**, entirely on your own computer.

1. **Find speech** – Silero VAD finds where people talk.
2. **Transcribe** – Qwen3-ASR (interviews, streams) or anime-whisper (ASMR, acted voices).
3. **Time it** – Qwen3-ForcedAligner times every word, so subtitles start and end with the speech.
4. **Understand** – an LLM in LM Studio reads the whole transcript and writes notes (summary, speakers, glossary) that you can correct.
5. **Translate** – overlapping batches with those notes, so names stay consistent and the tone fits the genre.
6. **Review and save** – `Name.ja.srt` and `Name.en.srt` next to your file, plus an MKV for audio files (cover art + audio + both subtitle tracks, English on by default).

Your original file is never modified. Long files are processed in short pieces cut only at pauses, and every subtitle is timed against the original, so there are no seams.

## Install

You need **uv** (it installs the right Python and everything else for you):

- Windows: `winget install astral-sh.uv`
- macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

Then, in this folder:

```
uv run jpen-scribe
```

The first run downloads the Python packages (about 3 GB, mostly PyTorch). The first job also downloads the speech models (2–5 GB) and the translation model (7–20 GB). After that, everything runs offline.

The app offers to download ffmpeg if you don't have it, and to install **llmster** (LM Studio's background engine) if you don't have LM Studio. If the LM Studio desktop app is installed, it uses that instead, since both share the same engine.

On Windows you can also double-click `jpen-scribe.bat`. Use Windows Terminal for the best look.

## Use

```
uv run jpen-scribe                      # open the app
uv run jpen-scribe "D:\audio\track.mp3"  # open the app with a file chosen
uv run jpen-scribe --check              # show detected GPU, ffmpeg and LM Studio
```

Pick the file, say what kind of audio it is, and press **Start**. The panel on the right explains each option as you move through it, including what fits on your GPU. ★ marks the recommended choice.

The single best way to improve quality is the **Notes for the AI** box: names and their English spellings, who is speaking, and what it's about. Type them in, choose a text, Markdown or HTML file, or do both. There's room for 6,000 characters (each Japanese character counts as three); the app tells you if it's too much.

**Speed vs. thinking.** Gemma 4 and Qwen 3.6 can "think" before answering. The *Let the translator think* option is on by default, which is the most careful choice but slow. Early measurements on a 3090 with Gemma 4 31B were about **15 s per subtitle line with thinking** and **2.5 s per line without**. An hour of dense speech (~900 lines) therefore takes roughly 3–4 hours with thinking, or about 40 minutes without. Transcription and timing take only a few minutes either way. The "read for context" step always thinks. Qwen 3.6 tends to think for so long that it runs out of room; when that happens twice in a job, JPEN Scribe stops asking it to think for the rest of that job.

**Watching the AI work.** While a job runs, press **A** (or the *Show AI output* button) to switch between the progress log and a live view of what the models are writing: the Japanese transcript as it's recognised, then the translator's thinking and answers. In `--run` mode, add `--show-ai` to print the same thing.

### Batch / no UI

```
uv run jpen-scribe --run FILE --content asmr --notes "Speaker: 小倉唯 (Yui Ogura)" --yes
```

Longer notes can come from a text, Markdown or HTML file. Use `--notes` as well to add something for just this recording:

```
uv run jpen-scribe --run FILE --content asmr --notes-file characters.md --notes "Only Flandre speaks in this one."
```

`--content` is one of `interview`, `asmr`, `stream` or `general`. Other options: `--speech`, `--translator`, `--no-think`, `--embed` (videos), `--no-mkv` and `--lmstudio http://otherpc:1234`. `--run` skips the review screens.

## Hardware

| | Speech step | Translation step |
|---|---|---|
| 24 GB GPU (3090/4090) | everything on GPU | Gemma 4 31B, fully on GPU |
| 8 GB GPU | fine | Gemma 4 12B, or 26B-A4B part in RAM (slower) |
| Apple Silicon | Apple GPU | depends on unified memory |
| CPU only | works, slowly | small models, slowly |

If a model doesn't fit on your GPU, the app tells you before it starts. Models that fit in GPU + RAM run but slowly; models that don't fit at all get a strong warning.

A laptop can use a desktop's GPU for translation: run LM Studio/llmster on the desktop with "serve on local network" enabled, and put `http://DESKTOP-IP:1234` under **Advanced → LM Studio address**.

## Adding better models later

Everything opinionated lives in `jpen_scribe/catalog.py`:

- **Translation model:** add a `TranslatorModel` with its LM Studio key. Nothing else needed.
- **Speech model:** add a `SpeechModel`. Hugging Face Whisper-style models work as `backend="whisper"`, and Qwen3-ASR-family models as `backend="qwen"`. A new kind of model needs a few lines in `speech.transcribe`.
- **Translation tone:** adjust or add `ContentType` entries.

## Where things go

- Subtitles and MKV: next to your file.
- Work in progress (resumable) and logs: your user cache/log folder (`--check` prints the log path). If a job is cancelled or crashes, running the same file again picks up where it stopped.
- Models: the Hugging Face cache (`~/.cache/huggingface`) and LM Studio's model folder.
