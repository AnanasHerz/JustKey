"""Single source of truth for every infer.py option the GUI exposes.

Each Option maps one infer.py argparse dest to a GUI control. `build_argv`
turns a values dict (dest -> value) into the infer.py command line, emitting
only values that differ from the CLI default so upstream default changes flow
through. `memory_mode` is the one GUI-only control: "auto" omits
--hann_chunk/--hann_stride/--low_vram so infer.py picks them from free VRAM.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INFER_SCRIPT = REPO_ROOT / "infer.py"

# Control kinds the settings panel knows how to build.
KINDS = {"path", "dir", "file", "float", "int", "bool", "choice", "edit_choice",
         "multi", "text", "fixed"}

GROUPS = [
    # (key, title, advanced)
    ("input", "Input & Output", False),
    ("outputs", "What to export", False),
    ("hints", "Hints (guide mattes)", False),
    ("color", "Color & Despill", False),
    ("memory", "GPU Memory", False),
    ("range", "Frame Range", True),
    ("input_color", "Input Color (advanced)", True),
    ("encoding", "Video Encoding", True),
    ("lowvram", "Low-VRAM Tuning", True),
    ("system", "System & Paths", True),
]


@dataclass(frozen=True)
class Option:
    dest: str                    # argparse dest / values-dict key
    kind: str                    # one of KINDS
    group: str                   # GROUPS key
    label: str
    tooltip: str
    default: object = None       # infer.py default (None = flag omitted)
    ui_default: object = None    # JustKey's initial control value, when it differs from infer.py's
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    decimals: int = 2
    choices: tuple = ()
    required: bool = False
    advanced: bool = False       # shown in the group's collapsed "More" area
    gui_only: bool = False       # no infer.py flag of its own
    enabled_when: tuple = field(default_factory=tuple)  # ((dest, value), ...)
    file_filter: str = ""

    @property
    def flag(self) -> str | None:
        return None if self.gui_only else f"--{self.dest}"

    @property
    def initial(self):
        return self.default if self.ui_default is None else self.ui_default


_MANUAL = (("memory_mode", "manual"),)
_VIDEO = (("output_format", "video"),)
_X26X = (("output_format", "video"), ("ffmpeg_codec", ("libx264", "libx265")))

OPTIONS: list[Option] = [
    # --- Input & Output -------------------------------------------------
    Option("input", "path", "input", "Input clip",
           "The green-screen footage to key: a video file, or a folder of image frames "
           "(PNG/EXR/...). Drag a file or folder onto this box.",
           default=None, required=True,
           file_filter="Video (*.mov *.mp4 *.mkv *.avi *.mxf *.webm);;All files (*)"),
    Option("frame_dir_fps", "float", "input", "Output FPS",
           "Frame rate of the output videos. A video input keeps its own frame rate (shown here, greyed "
           "out); for a folder of images, enter the rate the frames were shot at.",
           default=24.0, minimum=1.0, maximum=240.0, step=0.001, decimals=3),
    Option("output_dir", "dir", "input", "Output folder",
           "Where the keyed results are written. Filled in automatically next to the input clip.",
           default=None, required=True),
    Option("output_format", "choice", "input", "Output format",
           "Video: ProRes 4444 .mov movies (display-referred, clipped to 0-1). "
           "EXR: full-quality scene-linear OpenEXR image sequences for compositing.",
           default="video", choices=("video", "exr")),
    Option("exr_dtype", "choice", "input", "EXR precision",
           "Half (16-bit float) is smaller and enough for almost everything; "
           "Float (32-bit) keeps maximum precision.",
           default="half", choices=("half", "float"), enabled_when=(("output_format", "exr"),)),
    Option("frame_dir_linear", "bool", "input", "Frame folder is linear",
           "For a folder of EXR frames: treat them as scene-linear (typical for EXR plates, keeps "
           "values above 1.0) instead of display/sRGB. Only available when the input is an EXR folder.",
           default=False),
    # --- Outputs --------------------------------------------------------
    Option("outputs", "multi", "outputs", "Outputs",
           "Which results to write. Alpha: the black-and-white matte. Foreground: the "
           "un-premultiplied color plate. Checker: a despilled preview over a checkerboard. "
           "Cutout: color + alpha in one file (RGBA).",
           default=("alpha", "fg"), ui_default=("cutout",), choices=("alpha", "fg", "checker", "cutout")),
    Option("cutout_linear", "bool", "outputs", "Cutout in linear color",
           "Write the cutout as straight linear RGB (for VFX linear pipelines) instead of "
           "straight sRGB. Only affects the Cutout output.",
           default=False),
    # --- Hints ----------------------------------------------------------
    Option("hint_first_frame", "path", "hints", "First-frame hint matte",
           "Optional rough matte for the first frame (an image, or a folder whose first image "
           "is used). Helps the model know what the subject is.",
           default=None, file_filter="Images (*.png *.jpg *.jpeg *.tif *.tiff *.exr);;All files (*)"),
    Option("hint_video", "path", "hints", "Hint video",
           "Optional rough matte for every frame (a video or a folder of frames), e.g. from "
           "another keyer or rotoscoping.",
           default=None, file_filter="Video (*.mov *.mp4 *.mkv *.avi);;All files (*)"),
    Option("hint_quality", "float", "hints", "Hint trust",
           "How much to trust the hint you supplied. 0.95 = clean artist matte, "
           "0.75 = rough automatic hint, 0 = ignore it.",
           default=0.95, minimum=0.0, maximum=1.0, step=0.01),
    Option("no_carry_hint", "bool", "hints", "Don't carry hints forward",
           "Normally each window passes its predicted matte on as a hint for the next one. "
           "Turn this on to rely only on your own hint video on every frame.",
           default=False),
    Option("carry_hint_quality", "float", "hints", "Carried hint trust",
           "How much the model trusts the matte it carries over from the previous window.",
           default=0.95, minimum=0.0, maximum=1.0, step=0.01,
           enabled_when=(("no_carry_hint", False),)),
    # --- Color ----------------------------------------------------------
    Option("despill_strength", "float", "color", "Despill strength",
           "Removes green spill from the subject in the Checker and Cutout outputs. "
           "0 = none, 1 = full.",
           default=0.5, minimum=0.0, maximum=1.0, step=0.01),
    # --- Memory ---------------------------------------------------------
    Option("memory_mode", "choice", "memory", "Memory mode",
           "Auto measures free GPU memory and picks the largest window that fits each clip "
           "(recommended). Manual lets you set the window size and Low-VRAM mode yourself.",
           default="auto", choices=("auto", "manual"), gui_only=True),
    Option("hann_chunk", "int", "memory", "Window size (frames)",
           "How many frames the model looks at together. Bigger = steadier mattes over time "
           "but much more GPU memory. Presets: 80 (workstation), 48, 24, 8 (low memory).",
           default=None, ui_default=48, minimum=1, maximum=160, enabled_when=_MANUAL),
    Option("hann_stride", "int", "memory", "Window step (frames)",
           "Frames between the starts of neighbouring windows. Usually half the window size; "
           "must not exceed it.",
           default=None, ui_default=24, minimum=1, maximum=160, enabled_when=_MANUAL),
    Option("low_vram", "bool", "memory", "Low-VRAM mode",
           "Runs the model in stages to use far less GPU memory. Same result, slower. "
           "Recommended for 4K footage on consumer GPUs.",
           default=False, enabled_when=_MANUAL),
    Option("stage2_batch", "int", "memory", "Refiner batch size",
           "Frames rendered at once by the final refinement stage. Higher can be faster but "
           "uses more GPU memory.",
           default=1, minimum=1, maximum=64, advanced=True),
    Option("model_scale", "float", "memory", "Processing scale",
           "Resize the footage before keying (Lanczos). 1.0 = native resolution (best). "
           "Lower values save memory and time at the cost of detail.",
           default=1.0, minimum=0.25, maximum=2.0, step=0.05, advanced=True),
    Option("native_resolution", "fixed", "memory", "Native resolution",
           "Always on: results are written at the clip's own resolution. Shown for completeness.",
           default=True, advanced=True),
    # --- Frame range ----------------------------------------------------
    Option("num_frames", "int", "range", "Frame limit",
           "Process only this many frames (-1 / 'All' = the whole clip). Handy for quick tests.",
           default=-1, minimum=-1, maximum=1_000_000),
    Option("start_mode", "choice", "range", "Start at",
           "Where a limited frame range starts: the beginning, the middle, or a random point "
           "near the middle.",
           default="begin", choices=("begin", "middle", "random_middle")),
    Option("seed", "int", "range", "Random seed",
           "Seed for the 'random_middle' start point, so a random test range can be repeated.",
           default=0, minimum=0, maximum=2_147_483_647,
           enabled_when=(("start_mode", "random_middle"),)),
    # --- Input color ----------------------------------------------------
    Option("linear_brightness", "float", "input_color", "Input brightness",
           "Brightness multiplier applied to video input in linear light before keying. 1.0 = unchanged.",
           default=1.0, minimum=0.0, maximum=4.0, step=0.05),
    Option("linear_contrast", "float", "input_color", "Input contrast",
           "Contrast applied to video input in linear light before keying. 1.0 = unchanged.",
           default=1.0, minimum=0.0, maximum=4.0, step=0.05),
    Option("linear_contrast_pivot", "float", "input_color", "Contrast pivot",
           "The linear grey level that contrast pivots around. 0.18 = mid grey.",
           default=0.18, minimum=0.001, maximum=1.0, step=0.01, decimals=3),
    # --- Encoding -------------------------------------------------------
    Option("ffmpeg_codec", "choice", "encoding", "Codec",
           "ProRes 4444 .mov: opens in the free DaVinci Resolve on Linux. H.264/H.265 .mp4: much "
           "smaller, but the free Resolve on Linux can't read them. The Cutout is always ProRes 4444.",
           default="libx264", ui_default="prores_ks", choices=("prores_ks", "libx264", "libx265"),
           enabled_when=_VIDEO),
    Option("prores_quality", "int", "encoding", "ProRes quality",
           "Lower = better quality and bigger files. 4 keeps the key looking like the source at about a "
           "third of ffmpeg's default ProRes size; 8 is smaller still. Used by every ProRes movie.",
           default=4, minimum=1, maximum=32, gui_only=True, enabled_when=_VIDEO),
    Option("crf", "int", "encoding", "Quality (CRF)",
           "H.264/H.265 only. Lower = better quality and bigger files. 12 is visually lossless; 18-23 is typical.",
           default=12, minimum=0, maximum=51, enabled_when=_X26X),
    Option("preset", "choice", "encoding", "Encoder speed",
           "Slower presets make smaller files at the same quality.",
           default="medium", choices=("ultrafast", "superfast", "veryfast", "faster", "fast",
                                      "medium", "slow", "slower", "veryslow", "placebo"),
           enabled_when=_X26X),
    Option("pix_fmt", "edit_choice", "encoding", "Pixel format",
           "yuv444p10le = 10-bit full colour (default). yuv444p = 8-bit for older players. "
           "yuv420p = widest compatibility.",
           default="yuv444p10le",
           choices=("yuv444p10le", "yuv444p", "yuv422p10le", "yuv420p10le", "yuv420p"),
           enabled_when=_X26X),
    Option("bitrate", "text", "encoding", "Bitrate",
           "Optional target bitrate such as 50M. Leave empty to use the quality (CRF) setting.",
           default=None, enabled_when=_X26X),
    Option("ffmpeg_threads", "int", "encoding", "Encoder threads",
           "CPU threads per ffmpeg encoder.",
           default=2, minimum=1, maximum=64, enabled_when=_VIDEO),
    # --- Low-VRAM tuning ------------------------------------------------
    Option("low_vram_foundation_chunk", "int", "lowvram", "Foundation chunk",
           "Frames per batch when precomputing foundation-model features in Low-VRAM mode.",
           default=4, minimum=1, maximum=64),
    Option("low_vram_mlp_chunk_tokens", "int", "lowvram", "MLP chunk tokens",
           "Tokens per MLP chunk in Low-VRAM mode. Lower = less memory, slower.",
           default=65536, minimum=1024, maximum=1_048_576, step=1024),
    Option("low_vram_enc_frame_chunk", "int", "lowvram", "Encoder frame chunk",
           "Frames encoded at once in Low-VRAM mode.",
           default=1, minimum=1, maximum=64),
    Option("low_vram_swin_window_batch", "int", "lowvram", "Window-attention batch",
           "Attention windows processed at once in Low-VRAM mode.",
           default=16, minimum=1, maximum=1024),
    Option("low_vram_full_attn_query_chunk_tokens", "int", "lowvram", "Full-attention query chunk",
           "Query tokens per full-attention chunk in Low-VRAM mode.",
           default=2048, minimum=64, maximum=65536, step=64),
    # --- System ---------------------------------------------------------
    Option("weights", "file", "system", "Model weights",
           "CorridorKey checkpoint (.safetensors or legacy .pt). Empty = weights/corridorkey_v2.safetensors.",
           default=None, file_filter="Checkpoints (*.safetensors *.pt);;All files (*)"),
    Option("temp_dir", "dir", "system", "Cache folder",
           "Scratch space for intermediate features (can be several GB for long clips).",
           default=str(Path(tempfile.gettempdir()) / "corridorkey_v2")),
    Option("ffmpeg_bin", "file", "system", "ffmpeg program",
           "The ffmpeg executable used to read and write video.",
           default="ffmpeg"),
]

BY_DEST = {o.dest: o for o in OPTIONS}
assert len(BY_DEST) == len(OPTIONS), "duplicate dest"
assert all(o.kind in KINDS for o in OPTIONS)
assert {o.group for o in OPTIONS} <= {g for g, _, _ in GROUPS}
MEMORY_MANUAL_ONLY = ("hann_chunk", "hann_stride", "low_vram")
# Settings that belong to one clip and are not saved in presets.
PER_CLIP = ("input", "frame_dir_fps", "output_dir", "hint_first_frame", "hint_video")

# Quick picks carried over from run_interactive.py.
HANN_PRESETS = {"High (48/24)": (48, 24), "Medium (24/12)": (24, 12),
                "Low (8/4)": (8, 4), "Max continuity (80/40)": (80, 40)}
HINT_QUALITY_PRESETS = {"Clean artist matte": 0.95, "Rough automatic hint": 0.75}


def defaults() -> dict:
    """Initial values for every control."""
    return {o.dest: (list(o.initial) if isinstance(o.initial, tuple) else o.initial) for o in OPTIONS}


FRAME_GLOBS = ("*.exr", "*.png", "*.jpg", "*.jpeg")  # same as corridorkey.video_io.frame_paths
FOLDER_ONLY = ("frame_dir_fps", "frame_dir_linear")


def input_disables(inp: str | None) -> set[str]:
    """Frame-folder options that don't apply to this input: shown greyed out, left off the command line."""
    p = Path(inp) if inp else None
    if not (p and p.is_dir()):
        return set(FOLDER_ONLY)
    frames = [f for g in FRAME_GLOBS for f in p.glob(g)]
    off = set()
    if len(frames) < 2:
        off.add("frame_dir_fps")  # one image has no frame rate
    if not any(f.suffix == ".exr" for f in frames):
        off.add("frame_dir_linear")  # PNG/JPG are read as 8-bit display images
    return off


def is_enabled(dest: str, values: dict) -> bool:
    return all(values.get(k) in v if isinstance(v, tuple) else values.get(k) == v
               for k, v in BY_DEST[dest].enabled_when)


def _empty(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def validate(values: dict) -> list[str]:
    """Plain-English problems that would stop a render. Empty list = OK."""
    errs = []
    if _empty(values.get("input")):
        errs.append("Choose an input clip.")
    elif not Path(values["input"]).exists():
        errs.append(f"Input not found: {values['input']}")
    if _empty(values.get("output_dir")):
        errs.append("Choose an output folder.")
    if not values.get("outputs"):
        errs.append("Pick at least one output to export.")
    for dest in ("hint_first_frame", "hint_video", "weights"):
        v = values.get(dest)
        if not _empty(v) and not Path(v).exists():
            errs.append(f"{BY_DEST[dest].label} not found: {v}")
    if values.get("memory_mode") == "manual":
        c, s = values.get("hann_chunk"), values.get("hann_stride")
        if c and s and s > c:
            errs.append("Window step can't be larger than the window size.")
    for o in OPTIONS:
        v = values.get(o.dest)
        if o.kind in ("int", "float") and v is not None:
            if (o.minimum is not None and v < o.minimum) or (o.maximum is not None and v > o.maximum):
                errs.append(f"{o.label} must be between {o.minimum} and {o.maximum}.")
        if o.kind == "choice" and v not in o.choices:
            errs.append(f"{o.label}: '{v}' is not one of {', '.join(o.choices)}.")
    return errs


def build_argv(values: dict) -> list[str]:
    """infer.py arguments (without the interpreter/script) for these values."""
    argv: list[str] = []
    manual = values.get("memory_mode") == "manual"
    for o in OPTIONS:
        if o.gui_only or o.kind == "fixed":
            continue
        if o.dest in MEMORY_MANUAL_ONLY and not manual:
            continue
        if o.dest in FOLDER_ONLY and o.dest in input_disables(values.get("input")):
            continue  # greyed out for this input: a video keeps its own rate, PNGs are never linear
        v = values.get(o.dest, o.initial)
        if o.kind == "multi":
            v = sorted(v or ())
            if not o.required and v == sorted(o.default or ()):
                continue
            argv += [o.flag, *v]
            continue
        if _empty(v):
            continue
        if o.kind == "bool":
            if v:
                argv.append(o.flag)
            continue
        if not o.required and v == o.default:
            continue
        argv += [o.flag, str(v)]
    return argv


def markdown_rows(group: str) -> list[str]:
    """Rows for docs/gui/OPTIONS.md (kept generated so docs can't drift)."""
    rows = []
    for o in OPTIONS:
        if o.group != group:
            continue
        rng = ""
        if o.choices:
            rng = " / ".join(f"`{c}`" for c in o.choices)
        elif o.minimum is not None:
            rng = f"{o.minimum} – {o.maximum}"
        default = o.default if o.default is not None else (f"auto (UI: {o.ui_default})" if o.ui_default is not None else "—")
        flag = f"`{o.flag}`" if o.flag else "*(GUI only)*"
        cell = f"`{default}`"
        if o.ui_default is not None and o.default is not None:
            cell += f" (JustKey: `{o.ui_default}`)"
        rows.append(f"| {flag} | {o.kind} | {cell} | {rng} | {o.tooltip} |")
    return rows


if __name__ == "__main__":
    for key, title, _ in GROUPS:
        print(f"\n### {title}\n\n| Flag | Type | Default | Allowed | What it does |\n|---|---|---|---|---|")
        print("\n".join(markdown_rows(key)))
