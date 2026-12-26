"""Find out what GPU/RAM we have and whether a model will fit."""

import platform
import sys
from dataclasses import dataclass

import psutil

GB = 1024**3


@dataclass
class Hardware:
    accel: str            # "cuda", "mps" or "cpu"
    gpu_name: str
    vram_total_gb: float  # on Apple Silicon: the share of unified memory the GPU may use
    vram_free_gb: float
    ram_total_gb: float
    ram_free_gb: float

    def summary(self) -> str:
        ram = f"RAM {self.ram_total_gb:.0f} GB ({self.ram_free_gb:.0f} free)"
        if self.accel == "cuda":
            return f"GPU {self.gpu_name} · {self.vram_total_gb:.0f} GB VRAM ({self.vram_free_gb:.1f} free) · {ram}"
        if self.accel == "mps":
            return f"Apple GPU ({self.gpu_name}) · {ram} shared"
        return f"No supported GPU found (CPU only) · {ram}"


def detect() -> Hardware:
    import torch  # slow import; call this from a background thread

    vm = psutil.virtual_memory()
    ram_total, ram_free = vm.total / GB, vm.available / GB
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        return Hardware("cuda", torch.cuda.get_device_name(0), total / GB, free / GB, ram_total, ram_free)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        # macOS lets the GPU use roughly 70-75% of unified memory.
        gpu_share = ram_total * 0.7
        return Hardware("mps", platform.machine(), gpu_share, min(gpu_share, ram_free), ram_total, ram_free)
    return Hardware("cpu", "", 0.0, 0.0, ram_total, ram_free)


@dataclass
class Fit:
    level: str        # "gpu", "partial" (spills into RAM, slow) or "none"
    gpu: str          # value for `lms load --gpu`: "max", "off" or a 0-1 ratio
    need_gb: float
    text: str         # short label for menus


# Kept free for what JPEN Scribe itself still holds after the speech steps (about 0.3 GB) + a safety margin.
# Windows gets more: when the GPU is full its driver quietly spills into RAM (very slow) instead of reporting an
# error. Elsewhere the load fails cleanly and LMStudio.load() retries with less on the GPU.
HEADROOM_GB = 0.7 if sys.platform == "win32" else 0.45


def translator_fit(size_gb: float, hw: Hardware, estimate_gb: float | None = None) -> Fit:
    """Will an LLM of this file size fit, including its working memory (context cache)?
    `estimate_gb` is LM Studio's own estimate when we have one (more accurate than ours)."""
    kv = max(0.8, size_gb * 0.15) + 0.5
    need = estimate_gb if estimate_gb else size_gb + kv
    kv = max(kv, need - size_gb)
    if hw.accel == "cuda":
        budget = hw.vram_free_gb - HEADROOM_GB
        if need <= budget:
            return Fit("gpu", "max", need, "fits on GPU")
        if need <= budget + hw.ram_free_gb * 0.85:
            ratio = max(0.0, min(0.99, (budget - kv) / size_gb))
            pct = round(ratio * 100)
            return Fit("partial", f"{ratio:.2f}", need, f"{pct}% on GPU, rest in RAM (slower)")
        return Fit("none", "max", need, "too big for this PC")
    if hw.accel == "mps":
        if need <= hw.vram_total_gb:
            return Fit("gpu", "max", need, "fits")
        if need <= hw.ram_total_gb * 0.9:
            return Fit("partial", "max", need, "very tight on memory (slow)")
        return Fit("none", "max", need, "too big for this Mac")
    if need <= hw.ram_free_gb * 0.85:
        return Fit("partial", "off", need, "CPU only (slow)")
    return Fit("none", "off", need, "too big for this PC")


def speech_device(hw: Hardware, vram_needed_gb: float) -> tuple[str, str | None]:
    """Pick a torch device for the speech models. Returns (device, warning or None)."""
    if hw.accel == "cuda":
        if hw.vram_free_gb >= vram_needed_gb:
            return "cuda:0", None
        return "cpu", (
            f"Only {hw.vram_free_gb:.1f} GB of GPU memory is free but the speech model needs about "
            f"{vram_needed_gb:.0f} GB, so it will run on the CPU instead. This works but is much slower.\n\n"
            "Closing other GPU-heavy programs (or unloading models in LM Studio) may help."
        )
    if hw.accel == "mps":
        return "mps", None
    return "cpu", (
        "No supported GPU was found, so speech recognition will run on the CPU. "
        "Expect it to take several times longer than the audio itself."
    )
