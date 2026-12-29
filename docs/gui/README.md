# JustKey

JustKey is a desktop GUI for the CorridorKey 2.0 green-screen keyer. It builds
`infer.py` command lines from the settings you pick and runs them for you; the
keyer itself (`infer.py`, `corridorkey/`, `third_party/`, `scripts/`) is used
unchanged. Every option is listed in [OPTIONS.md](OPTIONS.md).

## Requirements

- Linux (tested on Pop!_OS / Ubuntu), Python 3.10 or newer with `python3-venv`
- NVIDIA GPU with the NVIDIA driver (`nvidia-smi` must work); 8 GB or more is
  comfortable, 6 GB works with Low-VRAM mode
- `ffmpeg` / `ffprobe` (`sudo apt install ffmpeg`)
- About 15 GB of disk: ~8 GB for `venv/` (PyTorch), ~5 GB for model weights

## Install

    ./setup_gui.sh

This creates `venv/`, installs PyTorch (CUDA 12.8), `requirements.txt` and
PySide6, downloads the model weights into `weights/` and `vfms/`, and adds
"JustKey" to your application menu. It is safe to re-run. Options:
`--skip-weights`, `--no-desktop`, `--uninstall-desktop`, `--check` (quick
health check), `--help`.

## Launch

Open **JustKey** from the application menu, or from the repo folder run:

    venv/bin/python -m justkey_gui

## The window

- **Top bar**: *Open clip…* and *Open output folder* on the left, *Quick check* and
  *Render* on the right.
- **Settings** (left): presets on top, warnings below them, then one card per group.
  Click a card's title to open or close it. Input, export, color and memory start
  open; hints, frame range, encoding and the expert groups start closed.
- **Preview** (middle): what to compare with, the view (wipe, side by side, before,
  after) and *Debug* above the image; playback below it.
- **Render queue** (bottom): one line while empty, a table with its buttons once you
  render something. Select a job to see it in the preview.

The small arrow button in the Settings and Render queue titles moves that panel to
its own window and back. JustKey follows your system's light or dark setting.

## Quick use

1. Open a clip, or drop one (video file or folder of frames) onto the window.
2. Pick what to export and adjust settings. Leave *Memory mode* on **Auto**
   unless you know you need manual window sizes. For a folder of frames, set
   *Output FPS* to the rate they were shot at (a video keeps its own rate).
3. Click **Render** (Ctrl+R) to add the clip to the render queue; it starts right away when Auto-start is on. Drop several clips at once to queue them all with the same settings.
4. Check the result in the preview; drag the before/after border to compare.

**Quick check** renders just the frame on screen with the current settings
(about 15–30 s, mostly loading the model) so you can judge a setting before a
full render. A first-frame hint is only used when that frame is frame 1.

**Exclude brush** (above the preview): paint over anything that is not green
screen, such as lights, stands or the edge of the studio. You paint on one frame
and the mask counts for every frame of that clip. Painted pixels are always fully
transparent in the result, at the clip's full size.

- Turn the brush on, then drag on the picture (a click makes a dot). Brush size:
  the slider, or `[` and `]`. While the brush is on the wipe line stays put;
  zooming and moving around still work.
- *Undo* (Ctrl+Z), *Redo* (Ctrl+Shift+Z), and *Reset mask* to clear everything
  (Undo brings it back).
- Each clip has its own mask, kept until you close JustKey. A queued render keeps
  the mask it was queued with.
- Painting saves render time when it reaches the edges of the picture: only the
  box around the unpainted area is keyed, so painting away half the picture takes
  about half the time and less GPU memory. A hole in the middle is cut out too,
  but doesn't render faster, because the keyer looks at the whole box at once.
  The text next to the buttons shows how much of the frame still goes to the keyer ("keying 75%").
- It needs *Processing scale* 1.0.

Preview: Ctrl + mouse wheel zooms at the mouse, hold the mouse wheel and drag to
move around, zoom all the way out to reset. Scrubbing gets smooth once
"preparing preview" in the bottom bar finishes; when you stop on a frame it
sharpens to full quality. **Debug** (top right of the preview) shows any raw clip
next to any earlier render, as if that render had just finished.

Results go to a `<clip>_JustKey` folder next to the clip unless you choose
another output folder, together with `<clip>_settings.txt`. By default that's one
`<clip>_cutout.mov`: ProRes 4444 with transparency, which the free DaVinci Resolve
on Linux opens (set its Alpha Mode to Straight if edges look off). Codec and
*ProRes quality* are under Video Encoding. Your settings are
saved automatically in `~/.config/justkey/settings.json`; presets live in
`~/.config/justkey/presets`.

## Troubleshooting

- **Out of GPU memory**: switch *Memory mode* to Auto, or turn on Low-VRAM mode
  and use a smaller window. Lowering *Processing scale* helps on 4K footage.
  Close other GPU-heavy programs (browsers, games) before rendering.
- **No NVIDIA GPU detected**: check that `nvidia-smi` runs in a terminal; if not,
  install the NVIDIA driver (Pop!_OS: use the NVIDIA ISO or `sudo apt install system76-driver-nvidia`).
- **ffmpeg missing**: `sudo apt install ffmpeg`.
- **Weights missing**: run `./setup_gui.sh` again or use *Tools → Download /
  repair model weights*.
- Run `./setup_gui.sh --check` to test the install without rendering.

## Tests

    QT_QPA_PLATFORM=offscreen venv/bin/python -m pytest tests/gui -q

Tests that need the GPU and weights are marked `gpu`; skip them with
`-m "not gpu"`. Test output goes to `gui_test_output/` (gitignored).
