"""Everything that touches ffmpeg/ffprobe. The source file is only ever read."""

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .errors import Cancelled, ScribeError

_TOOLS: tuple[str, str] | None = None
MEDIA_EXT = {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma", ".mka", ".mp4", ".mkv", ".webm",
             ".mov", ".avi", ".wmv", ".ts", ".m4v", ".flv"}


def find_ffmpeg() -> tuple[str, str] | None:
    """Return (ffmpeg, ffprobe) from PATH or from a previous private download, or None."""
    global _TOOLS
    if _TOOLS:
        return _TOOLS
    ff, fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ff and fp:
        _TOOLS = (ff, fp)
        return _TOOLS
    try:
        from static_ffmpeg import run

        plat = Path(run.get_platform_dir())
        exe = ".exe" if run.get_platform_key() == "win32" else ""
        ff, fp = plat / f"ffmpeg{exe}", plat / f"ffprobe{exe}"
        if ff.exists() and fp.exists():
            _TOOLS = (str(ff), str(fp))
            return _TOOLS
    except Exception:
        pass
    return None


def download_ffmpeg() -> tuple[str, str]:
    """Fetch a private copy of ffmpeg (used only by JPEN Scribe)."""
    global _TOOLS
    try:
        from static_ffmpeg import run

        _TOOLS = run.get_or_fetch_platform_executables_else_raise()
        return _TOOLS
    except Exception as e:
        raise ScribeError(
            f"Couldn't download ffmpeg: {e}",
            "Check your internet connection, or install ffmpeg yourself "
            "(Windows: `winget install Gyan.FFmpeg`, macOS: `brew install ffmpeg`, Linux: your package manager) "
            "and restart JPEN Scribe.",
        ) from e


def _tools() -> tuple[str, str]:
    t = find_ffmpeg()
    if not t:
        raise ScribeError("ffmpeg isn't available.", "Restart JPEN Scribe and let it download ffmpeg.")
    return t


@dataclass
class AudioTrack:
    index: int       # absolute stream index in the file
    label: str
    language: str = ""


@dataclass
class MediaInfo:
    path: Path
    duration: float
    audio: list[AudioTrack] = field(default_factory=list)
    has_video: bool = False          # a real moving video (not just cover art)
    cover_index: int | None = None   # stream index of embedded cover art, if any
    subtitle_count: int = 0

    @property
    def default_track(self) -> AudioTrack:
        """The Japanese track if one is labelled as such, else the first."""
        return next((t for t in self.audio if t.language in ("jpn", "ja", "jp")), self.audio[0])

    def describe(self) -> str:
        kind = "Video" if self.has_video else "Audio"
        extra = " with cover art" if self.cover_index is not None and not self.has_video else ""
        tracks = f", {len(self.audio)} audio tracks" if len(self.audio) > 1 else ""
        return f"{kind}{extra} · {fmt_duration(self.duration)}{tracks}"


def fmt_duration(sec: float) -> str:
    sec = int(round(sec))
    h, m, s = sec // 3600, sec // 60 % 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def probe(path: Path) -> MediaInfo:
    _, ffprobe = _tools()
    if not path.is_file():
        raise ScribeError(f"File not found: {path}")
    p = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if p.returncode != 0:
        raise ScribeError(
            f"ffmpeg can't read this file: {path.name}",
            (p.stderr.strip().splitlines() or ["(no details)"])[-1],
        )
    data = json.loads(p.stdout or "{}")
    info = MediaInfo(path, float(data.get("format", {}).get("duration") or 0))
    for s in data.get("streams", []):
        kind = s.get("codec_type")
        tags = s.get("tags", {})
        if kind == "audio":
            bits = [s.get("codec_name", "?")]
            if tags.get("language"):
                bits.append(tags["language"])
            if tags.get("title"):
                bits.append(tags["title"])
            if s.get("channels"):
                bits.append(f"{s['channels']}ch")
            info.audio.append(AudioTrack(int(s["index"]), f"Track {len(info.audio) + 1}: " + ", ".join(bits),
                                         tags.get("language", "").lower()))
        elif kind == "video":
            if s.get("disposition", {}).get("attached_pic"):
                if info.cover_index is None:
                    info.cover_index = int(s["index"])
            else:
                info.has_video = True
        elif kind == "subtitle":
            info.subtitle_count += 1
        if not info.duration and s.get("duration"):
            info.duration = float(s["duration"])
    if not info.audio:
        raise ScribeError(f"{path.name} has no audio track.")
    if info.duration <= 0:
        raise ScribeError(f"Couldn't work out how long {path.name} is.", "The file may be damaged.")
    return info


def _run_ffmpeg(args: list[str], duration: float, progress: Callable[[float], None] | None,
                cancelled: Callable[[], bool] | None, what: str) -> None:
    ffmpeg, _ = _tools()
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-y", "-progress", "pipe:1", "-nostats", *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    import threading

    err_lines: list[str] = []
    t = threading.Thread(target=lambda: err_lines.extend(proc.stderr), daemon=True)
    t.start()
    for line in proc.stdout:
        if cancelled and cancelled():
            proc.kill()
            proc.wait()
            raise Cancelled()
        if progress and line.startswith("out_time_us=") and duration > 0:
            try:
                progress(max(0.0, min(1.0, int(line.split("=", 1)[1]) / 1e6 / duration)))
            except ValueError:
                pass
    proc.wait()
    t.join(timeout=5)
    if proc.returncode != 0:
        detail = "".join(err_lines[-5:]).strip() or f"exit code {proc.returncode}"
        raise ScribeError(f"ffmpeg failed while {what}.", detail)


def extract_audio(info: MediaInfo, stream_index: int, out_wav: Path, progress=None, cancelled=None) -> None:
    """Decode the chosen audio track to 16 kHz mono WAV for the speech models."""
    tmp = out_wav.with_suffix(".part.wav")
    _run_ffmpeg(["-i", str(info.path), "-map", f"0:{stream_index}", "-vn", "-ac", "1", "-ar", "16000",
                 "-c:a", "pcm_s16le", str(tmp)], info.duration, progress, cancelled, "reading the audio")
    tmp.replace(out_wav)


def extract_cover(info: MediaInfo, out_png: Path) -> bool:
    if info.cover_index is None:
        return False
    try:
        _run_ffmpeg(["-i", str(info.path), "-map", f"0:{info.cover_index}", "-frames:v", "1", str(out_png)],
                    0, None, None, "extracting the cover art")
        return out_png.exists()
    except ScribeError:
        return False  # a broken cover is not worth failing the job over


_EVEN_SCALE = "scale=w='trunc(min(1920,iw)/2)*2':h=-2,format=yuv420p"

# Best first. Some Linux distros (Fedora) ship ffmpeg without x264; mpeg4 is built into every ffmpeg.
_STILL_ENCODERS = [
    ["-c:v", "libx264", "-tune", "stillimage", "-preset", "veryfast", "-crf", "20"],
    ["-c:v", "libopenh264", "-b:v", "1M", "-g", "250"],
    ["-c:v", "mpeg4", "-q:v", "3", "-g", "250"],
]


def _still_encoder() -> list[str]:
    """The first encoder that really works here. (Being listed by ffmpeg isn't enough: Fedora's OpenH264 can be a stub.)"""
    for enc in _STILL_ENCODERS[:-1]:
        try:
            _run_ffmpeg(["-f", "lavfi", "-i", "color=c=black:s=320x240:r=10", "-frames:v", "1", "-pix_fmt", "yuv420p",
                         *enc, "-f", "null", "-"], 0, None, None, "testing a video encoder")
            return enc
        except ScribeError:
            continue
    return _STILL_ENCODERS[-1]


def make_audio_mkv(info: MediaInfo, stream_index: int, cover: Path | None, en_srt: Path, ja_srt: Path,
                   out: Path, progress=None, cancelled=None) -> None:
    """Still picture + original audio (copied) + EN (default) and JA subtitles."""
    if cover:
        pic = ["-loop", "1", "-framerate", "10", "-i", str(cover)]
    else:
        pic = ["-f", "lavfi", "-i", "color=c=black:s=1280x720:r=10"]
    tmp = out.with_name(out.stem + ".part.mkv")
    encoder = _still_encoder()

    def args(audio_codec: str) -> list[str]:
        return [
            *pic, "-i", str(info.path), "-i", str(en_srt), "-i", str(ja_srt),
            "-map", "0:v", "-map", f"1:{stream_index}", "-map", "2", "-map", "3",
            *encoder, "-vf", _EVEN_SCALE, "-r", "10", "-c:a", audio_codec, "-c:s", "srt",
            "-metadata:s:s:0", "language=eng", "-metadata:s:s:0", "title=English",
            "-metadata:s:s:1", "language=jpn", "-metadata:s:s:1", "title=Japanese",
            "-disposition:v:0", "default", "-disposition:a:0", "default",
            "-disposition:s:0", "default", "-disposition:s:1", "0",
            "-t", f"{info.duration:.3f}", str(tmp),
        ]

    try:
        _run_ffmpeg(args("copy"), info.duration, progress, cancelled, "building the MKV")
    except ScribeError:
        # A few audio formats can't be copied into MKV; fall back to lossless FLAC.
        _run_ffmpeg(args("flac"), info.duration, progress, cancelled, "building the MKV")
    tmp.replace(out)


def embed_into_video(info: MediaInfo, en_srt: Path, ja_srt: Path, out: Path, progress=None, cancelled=None) -> None:
    """Copy the video's streams untouched and add EN (default) + JA subtitle tracks."""
    tmp = out.with_name(out.stem + ".part.mkv")

    def attempt(keep_old_subs: bool):
        n_old = info.subtitle_count if keep_old_subs else 0
        maps = ["-map", "0:v?", "-map", "0:a?"] + (["-map", "0:s?"] if keep_old_subs else []) + ["-map", "1", "-map", "2"]
        args = ["-i", str(info.path), "-i", str(en_srt), "-i", str(ja_srt), *maps, "-c", "copy",
                f"-c:s:{n_old}", "srt", f"-c:s:{n_old + 1}", "srt",
                "-disposition:s", "0",
                f"-metadata:s:s:{n_old}", "language=eng", f"-metadata:s:s:{n_old}", "title=English",
                f"-metadata:s:s:{n_old + 1}", "language=jpn", f"-metadata:s:s:{n_old + 1}", "title=Japanese",
                f"-disposition:s:{n_old}", "default", str(tmp)]
        _run_ffmpeg(args, info.duration, progress, cancelled, "embedding subtitles into the video")

    try:
        attempt(keep_old_subs=info.subtitle_count > 0)
    except ScribeError:
        if info.subtitle_count == 0:
            raise
        attempt(keep_old_subs=False)  # some subtitle formats can't go into MKV as-is; leave them out
    tmp.replace(out)
