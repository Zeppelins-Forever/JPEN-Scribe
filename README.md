# JPEN Scribe

Turns Japanese audio or video into **Japanese and English subtitles**, entirely on your own computer (or, if you choose, with the help of an [online AI service](#using-an-ai-service-instead)).

1. **Find speech** – Silero VAD finds where people talk.
2. **Transcribe** – Qwen3-ASR (interviews, streams) or anime-whisper (ASMR, acted voices).
3. **Time it** – Qwen3-ForcedAligner times every word, so subtitles start and end with the speech.
4. **Understand** – an LLM in LM Studio reads the whole transcript, with the file's name as an extra clue, and writes notes (summary, speakers, glossary) that you can correct.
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
uv run jpen-scribe "D:\audio\track.mp3"  # open the app with a file (or folder) chosen
uv run jpen-scribe --check              # show detected GPU, ffmpeg and LM Studio
```

Pick the file, say what kind of audio it is, and press **Start**. The panel on the right explains each option as you move through it, including what fits on your GPU. ★ marks the recommended choice.

The single best way to improve quality is the **Notes for the AI** box: names and their English spellings, who is speaking, and what it's about. Type them in, choose a text, Markdown or HTML file, or do both. There's room for 6,000 characters (each Japanese character counts as three); the app tells you if it's too much.

**Keeping the AI's notes.** While checking the AI's notes, press **F2** (*Save notes to a file*) to keep a copy, edits included. Or tick *Save the AI's notes to a text file* before starting to save them every time, as `Name.notes.txt` next to your file or in a folder you choose. A saved file works as a notes file for the next recording.

**Speed vs. thinking.** Gemma 4 and Qwen 3.6 can "think" before answering. The *Let the translator think* option is on by default, which is the most careful choice but slow. Early measurements on a 3090 with Gemma 4 31B were about **15 s per subtitle line with thinking** and **2.5 s per line without**. An hour of dense speech (~900 lines) therefore takes roughly 3–4 hours with thinking, or about 40 minutes without. Transcription and timing take only a few minutes either way. The "read for context" step always thinks. Qwen 3.6 tends to think for so long that it runs out of room; when that happens twice in a job, JPEN Scribe stops asking it to think for the rest of that job.

**Watching the AI work.** While a job runs, press **A** (or the *Show AI output* button) to switch between the progress log and a live view of what the models are writing: the Japanese transcript as it's recognised, then the translator's thinking and answers. In `--run` mode, add `--show-ai` to print the same thing.

### A whole folder

Tick **Process a whole folder** and choose the folder. Every audio and video file in it is done one after another with the same settings and notes, without stopping to ask anything, so the two review steps are left out. **View list** shows which files will be done and what's skipped: files that can't be read, files that already have English subtitles (untick to redo them), and the MKVs JPEN Scribe made itself.

While it runs you see every file's state next to the progress of the current one, and **A** still shows the AI output live. A file that fails, or has no speech, doesn't stop the others. You can stop at any time and press Start again later to do the rest.

### Batch / no UI

```
uv run jpen-scribe --run FILE --content asmr --notes "Speaker: 小倉唯 (Yui Ogura)" --yes
```

Longer notes can come from a text, Markdown or HTML file. Use `--notes` as well to add something for just this recording:

```
uv run jpen-scribe --run FILE --content asmr --notes-file characters.md --notes "Only Flandre speaks in this one."
```

FILE can also be a folder. Files that already have English subtitles are skipped:

```
uv run jpen-scribe --run FOLDER --recursive --content asmr --notes-file characters.md --save-notes
```

`--recursive` includes the folders inside it, `--redo` does finished files again, and `--save-notes` keeps the AI's notes next to each file (or `--save-notes FOLDER` for one place).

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

## Using an AI service instead

By default everything runs on your computer. If it isn't powerful enough, translation, speech recognition or both can use an AI service: open the **Translation model** or **Speech recognition model** menu and choose *Use an online or other AI service*. A window walks you through it and can test the connection.

| | Translation | Speech recognition |
|---|---|---|
| OpenAI | yes | yes |
| Anthropic (Claude) | yes | no, it can't take audio |
| Ollama Cloud | yes | no |
| Ollama on your computer or network | yes | no |
| Groq | as *Another OpenAI-compatible service* | yes (Whisper) |
| Other OpenAI-compatible services and servers | yes | if they offer `/audio/transcriptions` |

- **Cost.** ChatGPT and Claude subscriptions don't include API use; that's paid separately, by use.
- **Privacy.** For translation, the transcript, your notes and the file's name are sent to the service. For speech recognition, the audio is.
- **Content.** Some services refuse adult or violent material. Lines they won't translate are marked with **!**.
- **What stays local.** Finding speech and timing the subtitles always happen on your computer. That works without a GPU: a 12-thread desktop processor needed about 8 seconds per minute of audio for the timing.
- **Keys** are kept in `api-keys.json` in your user config folder, readable only by you, and are only ever sent to the address you entered them for. You can use an environment variable instead (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OLLAMA_API_KEY`, `GROQ_API_KEY`, or `JPEN_SCRIBE_API_KEY` for others).

With `--run`, use `--translator service` or `--speech service` for the service set up in the app.

## Adding better models later

Everything opinionated lives in `jpen_scribe/catalog.py`:

- **Translation model:** add a `TranslatorModel` with its LM Studio key. Nothing else needed.
- **Speech model:** add a `SpeechModel`. Hugging Face Whisper-style models work as `backend="whisper"`, and Qwen3-ASR-family models as `backend="qwen"`. A new kind of model needs a few lines in `speech.transcribe`.
- **Translation tone:** adjust or add `ContentType` entries.

## Where things go

- Subtitles, MKV and (if you ask for them) the AI's notes: next to your file.
- Work in progress (resumable) and logs: your user cache/log folder (`--check` prints the log path). If a job is cancelled or crashes, running the same file again picks up where it stopped.
- Models: the Hugging Face cache (`~/.cache/huggingface`) and LM Studio's model folder.
