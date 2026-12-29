# CorridorKey 2.0 options inventory

Every option, mode and input the keyer accepts, and how the JustKey GUI maps it.
Source of truth: `infer.py:main()` (argparse, 40 flags) → `corridorkey.runtime.InferenceConfig` / `WriterConfig` → `run_inference()`.
The GUI mapping lives in `justkey_gui/options.py`; the tables below are generated from it (`python -m justkey_gui.options`), and `tests/gui/test_coverage.py` fails if any infer.py flag is unmapped.

## Entry points

| Entry point | What it is | GUI handling |
|---|---|---|
| `infer.py` | The CLI. One clip per run, all options as flags. | Every flag mapped (tables below). The GUI worker runs this script. |
| `run_interactive.py` / `CorridorKey_DRAG_CLIPS_HERE.sh` | Terminal Q&A wrapper over `infer.py`: batch of clips, presets, per-clip hints. | Superseded: batch queue, presets (Hann 48/24, 24/12, 8/4, 80/40; hint trust 0.95/0.75) and per-clip hints are in the GUI. |
| `scripts/download_weights.py` | Fetches CorridorKey weights + C-RADIOv4, MoGe-2, RVM. Flags: `--package_root` (repo root), `--corridorkey_repo` (HF repo), `--corridorkey_revision` (none = latest), `--skip_corridorkey` (bool). Skips files already present. | Run by `setup_gui.sh` and by the GUI's *Tools → Download / repair model weights*. |
| `scripts/convert_to_safetensors.py` | Converts legacy `.pt` checkpoints. `--weights_dir` (default `weights/`), `--output_dir` (default = weights_dir). | Not needed: `--weights` already accepts `.pt`. |
| `scripts/smoke_test_runtime.py` | Import/load check. `--package_root`, `--load_model` (bool). | Run by `setup_gui.sh --check`. |

## Inputs

- **Input clip** (`--input`, required): a video file (anything ffmpeg reads) or a directory of image frames (PNG/JPG/TIFF/EXR). Directories use `--frame_dir_fps` and `--frame_dir_linear`.
- **Hints** (both optional, can be combined): `--hint_first_frame` = a matte image (or folder → first image) for frame 1 only; `--hint_video` = a matte video/folder covering every frame.
- **Exclusion mask** *(GUI only, no flag)*: painted with the *Exclude brush* above the preview, one mask per clip for all of its frames. It travels to the render worker in the job file; `justkey_gui/exclusion.py` crops and fills the frames there before the model sees them.
- **Weights** (`--weights`): defaults to `weights/corridorkey_v2.safetensors`. Foundation models are always read from `vfms/`.

## Modes

| Mode | Values | How it is selected |
|---|---|---|
| Memory | **Auto** (default) / Manual | Auto when none of `--hann_chunk`, `--hann_stride`, `--low_vram` is passed: `apply_auto_vram()` picks the largest window that fits free VRAM per clip (`select_vram_profile`, preferring a bigger low-VRAM window over a smaller normal one; falls back to 1-frame low-VRAM). Passing any of the three switches to manual. |
| Low-VRAM | off / on | `--low_vram`, or chosen by Auto. Staged inference (features cached to `--temp_dir`); exact same result, slower. The `--low_vram_*` knobs apply whenever it is on, including when Auto turns it on. |
| Hint | none / first frame / full video / both | Which hint paths are set. `--no_carry_hint` makes the hint video authoritative on every frame. |
| Output format | video / exr | `--output_format`. Video = ProRes 4444 `.mov` (JustKey's default `--ffmpeg_codec prores_ks`; the worker writes it as `.mov`, quality from *ProRes quality*) or H.264/H.265 `.mp4`; EXR = unclamped linear sequences (`--exr_dtype`). |
| Frame range | all / limited | `--num_frames N` (-1 = all) with `--start_mode` and `--seed`. |

## Outputs written to `--output_dir`

`<clip>` is the input file/folder name.

| Choice | Video format | EXR format |
|---|---|---|
| `alpha` | `<clip>_alpha.mov` (`.mp4` with H.264/H.265) | `<clip>_alpha_exr/` (1 ch) |
| `fg` (aliases `raw_fg`, `foreground`) | `<clip>_fg.mov` (`.mp4` with H.264/H.265) | `<clip>_fg_exr/` (3 ch) |
| `checker` | `<clip>_checker_comp_despillNNN.mov` (NNN = despill×100; `.mp4` with H.264/H.265) | `..._exr/` (3 ch) |
| `cutout` | `<clip>_cutout.mov` (RGBA) | `<clip>_cutout_exr/` (4 ch) |

Always also `<clip>_settings.txt`. Default outputs: `alpha fg` in infer.py; JustKey ticks only `cutout` (one ProRes 4444 file with alpha).

## Constraints and failure behaviour

- CUDA GPU required (`RuntimeError` otherwise); `ffmpeg` must be runnable (`require_ffmpeg`). No silent CPU fallback.
- `--hann_stride` should not exceed `--hann_chunk`; if only `--hann_chunk` is given, stride = chunk // 2. Manual mode without either uses 80/40 in infer.py; the GUI pre-fills 48/24 (run_interactive's recommended preset).
- Frames are padded internally to a multiple of the model's shape quantum (e.g. 1440 → 1536 rows); outputs are cropped back to native size.
- `--native_resolution` is accepted but has no effect (native is always used).
- `HF_HUB_OFFLINE=1`: nothing is downloaded at render time.
- VRAM estimate: `estimate_peak_vram_gb(megapixels, frames, low_vram)` with margin ×1.1 + 0.3 GB. Measured table in `corridorkey/runtime.py` (`_VRAM_PEAK_GB`); the GUI reads it from there for its warnings.

## All infer.py flags by GUI section

Sections marked advanced start collapsed. Types: `path` = file or folder (drag-and-drop), `dir`/`file` = picker, `multi` = checkboxes, `edit_choice` = dropdown that also accepts typed values, `fixed` = shown read-only.

### Input & Output

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| `--input` | path | `—` |  | The green-screen footage to key: a video file, or a folder of image frames (PNG/EXR/...). Drag a file or folder onto this box. |
| `--frame_dir_fps` | float | `24.0` | 1.0 – 240.0 | Frame rate of the output videos. A video input keeps its own frame rate (shown here, greyed out); for a folder of images, enter the rate the frames were shot at. |
| `--output_dir` | dir | `—` |  | Where the keyed results are written. Filled in automatically next to the input clip. |
| `--output_format` | choice | `video` | `video` / `exr` | Video: ProRes 4444 .mov movies (display-referred, clipped to 0-1). EXR: full-quality scene-linear OpenEXR image sequences for compositing. |
| `--exr_dtype` | choice | `half` | `half` / `float` | Half (16-bit float) is smaller and enough for almost everything; Float (32-bit) keeps maximum precision. |
| `--frame_dir_linear` | bool | `False` |  | For a folder of EXR frames: treat them as scene-linear (typical for EXR plates, keeps values above 1.0) instead of display/sRGB. Only available when the input is an EXR folder. |

### What to export

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| `--outputs` | multi | `('alpha', 'fg')` (JustKey: `('cutout',)`) | `alpha` / `fg` / `checker` / `cutout` | Which results to write. Alpha: the black-and-white matte. Foreground: the un-premultiplied color plate. Checker: a despilled preview over a checkerboard. Cutout: color + alpha in one file (RGBA). |
| `--cutout_linear` | bool | `False` |  | Write the cutout as straight linear RGB (for VFX linear pipelines) instead of straight sRGB. Only affects the Cutout output. |

### Color & Despill

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| `--despill_strength` | float | `0.5` | 0.0 – 1.0 | Removes green spill from the subject in the Checker and Cutout outputs. 0 = none, 1 = full. |

### GPU Memory

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| *(GUI only)* | choice | `auto` | `auto` / `manual` | Auto measures free GPU memory and picks the largest window that fits each clip (recommended). Manual lets you set the window size and Low-VRAM mode yourself. |
| `--hann_chunk` | int | `auto (UI: 48)` | 1 – 160 | How many frames the model looks at together. Bigger = steadier mattes over time but much more GPU memory. Presets: 80 (workstation), 48, 24, 8 (low memory). |
| `--hann_stride` | int | `auto (UI: 24)` | 1 – 160 | Frames between the starts of neighbouring windows. Usually half the window size; must not exceed it. |
| `--low_vram` | bool | `False` |  | Runs the model in stages to use far less GPU memory. Same result, slower. Recommended for 4K footage on consumer GPUs. |
| `--stage2_batch` | int | `1` | 1 – 64 | Frames rendered at once by the final refinement stage. Higher can be faster but uses more GPU memory. |
| `--model_scale` | float | `1.0` | 0.25 – 2.0 | Resize the footage before keying (Lanczos). 1.0 = native resolution (best). Lower values save memory and time at the cost of detail. |
| `--native_resolution` | fixed | `True` |  | Always on: results are written at the clip's own resolution. Shown for completeness. |

### Hints (guide mattes)

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| `--hint_first_frame` | path | `—` |  | Optional rough matte for the first frame (an image, or a folder whose first image is used). Helps the model know what the subject is. |
| `--hint_video` | path | `—` |  | Optional rough matte for every frame (a video or a folder of frames), e.g. from another keyer or rotoscoping. |
| `--hint_quality` | float | `0.95` | 0.0 – 1.0 | How much to trust the hint you supplied. 0.95 = clean artist matte, 0.75 = rough automatic hint, 0 = ignore it. |
| `--no_carry_hint` | bool | `False` |  | Normally each window passes its predicted matte on as a hint for the next one. Turn this on to rely only on your own hint video on every frame. |
| `--carry_hint_quality` | float | `0.95` | 0.0 – 1.0 | How much the model trusts the matte it carries over from the previous window. |

### Frame Range

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| `--num_frames` | int | `-1` | -1 – 1000000 | Process only this many frames (-1 / 'All' = the whole clip). Handy for quick tests. |
| `--start_mode` | choice | `begin` | `begin` / `middle` / `random_middle` | Where a limited frame range starts: the beginning, the middle, or a random point near the middle. |
| `--seed` | int | `0` | 0 – 2147483647 | Seed for the 'random_middle' start point, so a random test range can be repeated. |

### Video Encoding

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| `--ffmpeg_codec` | choice | `libx264` (JustKey: `prores_ks`) | `prores_ks` / `libx264` / `libx265` | ProRes 4444 .mov: opens in the free DaVinci Resolve on Linux. H.264/H.265 .mp4: much smaller, but the free Resolve on Linux can't read them. The Cutout is always ProRes 4444. |
| *(GUI only)* | int | `4` | 1 – 32 | Lower = better quality and bigger files. 4 keeps the key looking like the source at about a third of ffmpeg's default ProRes size; 8 is smaller still. Used by every ProRes movie. |
| `--crf` | int | `12` | 0 – 51 | H.264/H.265 only. Lower = better quality and bigger files. 12 is visually lossless; 18-23 is typical. |
| `--preset` | choice | `medium` | `ultrafast` / `superfast` / `veryfast` / `faster` / `fast` / `medium` / `slow` / `slower` / `veryslow` / `placebo` | Slower presets make smaller files at the same quality. |
| `--pix_fmt` | edit_choice | `yuv444p10le` | `yuv444p10le` / `yuv444p` / `yuv422p10le` / `yuv420p10le` / `yuv420p` | yuv444p10le = 10-bit full colour (default). yuv444p = 8-bit for older players. yuv420p = widest compatibility. |
| `--bitrate` | text | `—` |  | Optional target bitrate such as 50M. Leave empty to use the quality (CRF) setting. |
| `--ffmpeg_threads` | int | `2` | 1 – 64 | CPU threads per ffmpeg encoder. |

### Input Color (advanced)

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| `--linear_brightness` | float | `1.0` | 0.0 – 4.0 | Brightness multiplier applied to video input in linear light before keying. 1.0 = unchanged. |
| `--linear_contrast` | float | `1.0` | 0.0 – 4.0 | Contrast applied to video input in linear light before keying. 1.0 = unchanged. |
| `--linear_contrast_pivot` | float | `0.18` | 0.001 – 1.0 | The linear grey level that contrast pivots around. 0.18 = mid grey. |

### Low-VRAM Tuning

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| `--low_vram_foundation_chunk` | int | `4` | 1 – 64 | Frames per batch when precomputing foundation-model features in Low-VRAM mode. |
| `--low_vram_mlp_chunk_tokens` | int | `65536` | 1024 – 1048576 | Tokens per MLP chunk in Low-VRAM mode. Lower = less memory, slower. |
| `--low_vram_enc_frame_chunk` | int | `1` | 1 – 64 | Frames encoded at once in Low-VRAM mode. |
| `--low_vram_swin_window_batch` | int | `16` | 1 – 1024 | Attention windows processed at once in Low-VRAM mode. |
| `--low_vram_full_attn_query_chunk_tokens` | int | `2048` | 64 – 65536 | Query tokens per full-attention chunk in Low-VRAM mode. |

### System & Paths

| Flag | Type | Default | Allowed | What it does |
|---|---|---|---|---|
| `--weights` | file | `—` |  | CorridorKey checkpoint (.safetensors or legacy .pt). Empty = weights/corridorkey_v2.safetensors. |
| `--temp_dir` | dir | `/tmp/corridorkey_v2` |  | Scratch space for intermediate features (can be several GB for long clips). |
| `--ffmpeg_bin` | file | `ffmpeg` |  | The ffmpeg executable used to read and write video. |
