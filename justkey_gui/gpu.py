"""GPU / clip detection and plain-English VRAM fit warnings.

Never imports torch: GPUs come from nvidia-smi, clips from ffprobe/cv2, and the
VRAM table and auto-selection logic are lifted out of corridorkey/runtime.py
with `ast` so they stay in sync with upstream without loading CUDA.
"""
from __future__ import annotations

import ast
import dataclasses
import functools
import glob
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from . import exclusion
from .options import BY_DEST, FRAME_GLOBS, REPO_ROOT, defaults

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # before cv2 is imported anywhere

RUNTIME_PY = REPO_ROOT / "corridorkey" / "runtime.py"
_RUNTIME_NAMES = {"_VRAM_PEAK_GB", "_VRAM_MARGIN_SCALE", "_VRAM_MARGIN_GB", "_interp",
                  "estimate_peak_vram_gb", "select_vram_profile"}
MIN_GPU_MB = 5800  # "6 GB" cards report a little under 6144 MiB
STAGE2_HEADROOM_GB = 1.5


@dataclass
class GpuInfo:
    index: int
    name: str
    total_mb: int
    free_mb: int


@dataclass
class ClipInfo:
    width: int
    height: int
    frames: int
    fps: float


def detect_gpus() -> list[GpuInfo]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.splitlines():
        try:
            idx, rest = line.split(",", 1)
            name, total, free = rest.rsplit(",", 2)  # names may contain commas
            gpus.append(GpuInfo(int(idx), name.strip(), int(total), int(free)))
        except ValueError:  # blank line or "[N/A]" memory
            continue
    return gpus


def _rate(text) -> float:
    try:
        return float(Fraction(text))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def probe_clip(path: str) -> ClipInfo | None:
    p = Path(path)
    try:
        if p.is_dir():
            files = sorted(f for g in FRAME_GLOBS for f in glob.glob(str(p / g)))
            if not files:
                return None
            import cv2
            img = cv2.imread(files[0], cv2.IMREAD_UNCHANGED)
            if img is None:
                return None
            # Frame folders have no rate of their own; infer.py uses --frame_dir_fps.
            return ClipInfo(img.shape[1], img.shape[0], len(files), float(BY_DEST["frame_dir_fps"].default))
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,duration:format=duration",
             "-of", "json", str(p)],
            capture_output=True, text=True, timeout=15, check=True).stdout
        info = json.loads(out)
        s = info["streams"][0]
        fps = _rate(s.get("avg_frame_rate")) or _rate(s.get("r_frame_rate"))
        nb = s.get("nb_frames", "")
        frames = int(nb) if str(nb).isdigit() else 0
        if not frames:
            duration = s.get("duration") or info.get("format", {}).get("duration") or 0
            frames = round(float(duration) * fps)
        return ClipInfo(int(s["width"]), int(s["height"]), frames, fps)
    except Exception:  # unreadable clip, missing ffprobe, odd metadata: caller shows "unknown"
        return None


@functools.cache
def _runtime() -> dict | None:
    """VRAM helpers + shape_quantum from corridorkey/runtime.py, or None."""
    try:
        tree = ast.parse(RUNTIME_PY.read_text())
        keep, ns = [], {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in _RUNTIME_NAMES:
                keep.append(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(getattr(t, "id", None) in _RUNTIME_NAMES for t in targets):
                    keep.append(node)
            elif isinstance(node, ast.ClassDef) and node.name == "InferenceConfig":
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and getattr(item.target, "id", None) == "shape_quantum":
                        ns["shape_quantum"] = int(ast.literal_eval(item.value))
        exec(compile(ast.Module(body=keep, type_ignores=[]), str(RUNTIME_PY), "exec"), ns)
        if _RUNTIME_NAMES - ns.keys() or "shape_quantum" not in ns:
            raise LookupError("runtime.py changed")
        return ns
    except Exception:
        pass
    try:  # slow path: pulls in torch, but only if upstream renamed something
        from corridorkey import runtime as rt
        ns = {n: getattr(rt, n) for n in _RUNTIME_NAMES}
        ns["shape_quantum"] = int(rt.InferenceConfig.shape_quantum)
        return ns
    except Exception:
        return None


def _rt() -> dict:
    rt = _runtime()
    if rt is None:
        raise RuntimeError("CorridorKey VRAM tables could not be read from corridorkey/runtime.py")
    return rt


def _model_hw(clip: ClipInfo, model_scale: float = 1.0) -> tuple[int, int]:
    """Model input size: scaled like video_io.scaled_hw, then padded to shape_quantum."""
    q = _rt()["shape_quantum"]
    h, w = (max(1, int(round(x * float(model_scale)))) for x in (clip.height, clip.width))
    return max(q, -(-h // q) * q), max(q, -(-w // q) * q)


def _needed_gb(estimate: float) -> float:
    rt = _rt()
    return estimate * rt["_VRAM_MARGIN_SCALE"] + rt["_VRAM_MARGIN_GB"]


def estimate_peak_gb(megapixels: float, frames: int, low_vram: bool) -> float:
    return float(_rt()["estimate_peak_vram_gb"](megapixels, frames, low_vram))


def auto_profile(clip: ClipInfo, budget_gb: float, model_scale: float = 1.0) -> tuple[int, int, bool, float]:
    """(chunk, stride, low_vram, estimate) as infer.py's Auto memory mode would pick."""
    h, w = _model_hw(clip, model_scale)
    frames = clip.frames if clip.frames > 0 else 1_000_000  # unknown length: assume long
    chunk, stride, low_vram, est = _rt()["select_vram_profile"]((h, w), frames, budget_gb)
    return int(chunk), int(stride), bool(low_vram), float(est)


def startup_warnings(gpus: list[GpuInfo]) -> list[str]:
    warns = []
    if not gpus:
        warns.append("No NVIDIA GPU found (nvidia-smi is missing or not responding). "
                     "Rendering needs an NVIDIA GPU with the NVIDIA driver installed.")
    elif max(g.total_mb for g in gpus) < MIN_GPU_MB:
        g = max(gpus, key=lambda g: g.total_mb)
        warns.append(f"{g.name} has only {g.total_mb / 1024:.1f} GB of memory; CorridorKey needs "
                     "about 6 GB. Use Auto memory mode and a lower processing scale.")
    missing_tools = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing_tools:
        warns.append(f"{' and '.join(missing_tools)} not found on PATH; it is needed to read and "
                     "write video. Install it with: sudo apt install ffmpeg")
    missing = [] if (REPO_ROOT / "weights/corridorkey_v2.safetensors").is_file() else ["weights/corridorkey_v2.safetensors"]
    for sub in ("cradio", "moge", "rvm"):
        d = REPO_ROOT / "vfms" / sub
        if not d.is_dir() or not any(not f.name.startswith(".") for f in d.iterdir()):
            missing.append(f"vfms/{sub}")
    if missing:
        warns.append(f"Model weights missing: {', '.join(missing)}. Run ./setup_gui.sh or "
                     "Tools → Download / repair model weights.")
    return warns


def fit_warnings(values: dict, clip: ClipInfo | None, gpu: GpuInfo | None) -> list[str]:
    """Plain-English problems with the current memory settings. Empty list = looks OK."""
    if gpu is None:
        return ["No NVIDIA GPU detected — rendering needs a CUDA GPU."]
    v = {**defaults(), **values}
    warns = []
    scale = float(v["model_scale"] or 1.0)
    if scale > 1:
        warns.append(f"Processing scale {scale:g} enlarges the footage before keying: much more "
                     "GPU memory and time, and no real extra detail. 1.0 is native resolution.")
    if clip is None or _runtime() is None:
        return warns
    budget = gpu.free_mb / 1024
    frames = clip.frames
    if (v["num_frames"] or -1) > 0:
        frames = min(frames, v["num_frames"]) if frames > 0 else v["num_frames"]
    box = exclusion.crop_box(exclusion.rasterize(v["exclusion"])) if v.get("exclusion") else None
    if box:  # the model only sees the box around the unpainted area
        clip = dataclasses.replace(clip, width=box[3] - box[2], height=box[1] - box[0])
    h, w = _model_hw(clip, scale)
    where = f"at {w}x{h} (model input)"
    if v["memory_mode"] == "manual":
        chunk, low = int(v["hann_chunk"] or 1), bool(v["low_vram"])
        est = estimate_peak_gb(h * w / 1e6, min(chunk, frames or chunk), low)
        if _needed_gb(est) > budget:
            fix = ("use a smaller window or switch Memory mode to Auto" if low else
                   "turn on Low-VRAM mode, use a smaller window, or switch Memory mode to Auto")
            warns.append(f"The {chunk}-frame window{' in Low-VRAM mode' if low else ''} {where} needs "
                         f"an estimated {_needed_gb(est):.1f} GB of GPU memory, but only "
                         f"{budget:.1f} GB is free on {gpu.name}. To avoid running out of memory, {fix}.")
    else:
        _, _, _, est = auto_profile(dataclasses.replace(clip, frames=frames), budget, scale)
        if _needed_gb(est) > budget:
            warns.append(f"Even the smallest setting (1-frame window, Low-VRAM) {where} needs an "
                         f"estimated {_needed_gb(est):.1f} GB of GPU memory, but only {budget:.1f} GB "
                         f"is free on {gpu.name}. Lower the processing scale.")
    if int(v["stage2_batch"] or 1) > 1 and budget - _needed_gb(est) < STAGE2_HEADROOM_GB:
        warns.append(f"Refiner batch size {v['stage2_batch']} uses extra GPU memory and the estimated "
                     f"headroom is only {max(0.0, budget - _needed_gb(est)):.1f} GB. "
                     "Set it back to 1 if rendering runs out of memory.")
    return warns
