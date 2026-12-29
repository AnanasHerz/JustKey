"""Exclusion mask on the render side: painted pixels never reach the keying model and come out transparent.

A mask is {"size": [width, height], "strokes": [[diameter, [[x, y], ...]], ...]} in source-image pixels.
`install` patches the engine's frame I/O inside the render worker, so infer.py and corridorkey/ stay unmodified:
  - frames and hints are cropped to the box around everything unpainted, so every model stage gets less to do;
  - painted pixels inside that box are replaced by the clip's own screen colour (the model has no alpha input);
  - rendered frames are put back at full size, with alpha 0 wherever it was painted.
The box is the only real saving: attention in the model is global, so a hole in the middle can't be left out.
"""
from __future__ import annotations

import cv2
import numpy as np

QUANTUM = 128  # model input sizes are multiples of this (InferenceConfig.shape_quantum)
CHROMA_GREEN = (0.0, 177 / 255, 64 / 255)  # stand-in when a frame shows no green
ALL_PAINTED = "The whole picture is painted out, so there is nothing left to key. Undo or reset some brush strokes."


def draw_stroke(raster: np.ndarray, stroke) -> None:
    size, pts = stroke
    for a, b in zip(pts, pts[1:] or pts):
        cv2.line(raster, a, b, 1, size)  # thick lines get round caps, so segments join without gaps


def rasterize(mask: dict) -> np.ndarray:
    """uint8 (height, width): 1 = painted."""
    w, h = mask["size"]
    raster = np.zeros((h, w), np.uint8)
    for stroke in mask["strokes"]:
        draw_stroke(raster, stroke)
    return raster


def crop_box(raster: np.ndarray, quantum: int = QUANTUM) -> tuple[int, int, int, int] | None:
    """(top, bottom, left, right) of the area the model still has to see; None when everything is painted."""
    box = []
    for axis, size in ((1, raster.shape[0]), (0, raster.shape[1])):
        used = np.flatnonzero((raster == 0).any(axis=axis))
        if not len(used):
            return None
        lo, hi = int(used[0]), int(used[-1]) + 1
        want = min(size, -(-(hi - lo) // quantum) * quantum)  # the model rounds up anyway: use real frame area
        lo = min(max(0, lo - (want - (hi - lo)) // 2), size - want)
        box += [lo, lo + want]
    return tuple(box)


def screen_fill(rgb: np.ndarray, painted: np.ndarray) -> np.ndarray:
    """The green screen as it would look behind the painted pixels: smooth sRGB (0-1) at 1/8 size.
    Carried on from right next to them, so the model sees neither an object nor an edge there."""
    small, hidden = rgb[::8, ::8], painted[::8, ::8]
    if small.dtype == np.uint8:
        small = np.float32(small) / 255
    green = (hidden == 0) & (small[..., 1] > 1.15 * np.maximum(small[..., 0], small[..., 2]) + 0.05)
    typical = np.median(small[green], axis=0) if green.any() else np.float32(CHROMA_GREEN)
    weight = np.float32(green)
    near = cv2.GaussianBlur(small * weight[..., None], (0, 0), 8)
    return np.float32((near + 1e-3 * typical) / (cv2.GaussianBlur(weight, (0, 0), 8)[..., None] + 1e-3))


def install(mask: dict) -> str:
    """Patch the engine in this process to key only what `mask` leaves. Returns the line for the settings log."""
    import torch
    from corridorkey import color_utils, runtime, video_io

    raster = rasterize(mask)
    box = crop_box(raster)
    if box is None:
        raise ValueError(ALL_PAINTED)
    H, W = raster.shape
    top, bottom, left, right = box
    h, w = bottom - top, right - left
    painted = raster[top:bottom, left:right].copy()  # inside the box; everything outside it is painted anyway
    kept = torch.from_numpy(painted == 0)

    def cover(img, fill):
        cv2.copyTo(cv2.resize(fill, (w, h)), painted, img[top:bottom, left:right])

    full_shape = None

    def crop_meta(probe):
        def probe_cropped(*args, **kwargs):
            nonlocal full_shape
            meta = probe(*args, **kwargs)
            if meta["source_hw"] != (H, W):
                raise ValueError(f"The exclusion mask was painted on a {W}x{H} picture, but this clip is "
                                 f"{meta['source_hw'][1]}x{meta['source_hw'][0]}. Reset the mask and paint it again")
            if meta["model_native_hw"] != (H, W):
                raise ValueError("The exclusion brush needs Processing scale 1.0")
            pad_h, pad_w = (video_io.ceil_to_multiple(n, kwargs["shape_quantum"]) - n for n in (h, w))
            full_shape = meta["shape_hw"]
            meta["shape_hw"] = (h + pad_h, w + pad_w)
            meta["pad"] = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
            return meta
        return probe_cropped

    def auto_vram(cfg, shape_hw, num_frames, _orig=runtime.apply_auto_vram):
        # Keep the windows an unpainted render would get. Sized for the crop, Auto trades the saving for bigger
        # low-VRAM windows, and those ran out of memory on a 12 GB card where the full frame had been fine.
        _orig(cfg, full_shape, num_frames)

    def video_views(frame_bgr, meta, *, need_model, _orig=video_io.preprocess_video_frame_views):
        if painted.any():
            fill = screen_fill(frame_bgr[top:bottom, left:right, ::-1], painted)
            cover(frame_bgr, np.uint8(fill[..., ::-1] * 255 + 0.5))
        return _orig(frame_bgr, meta, need_model=need_model)

    def folder_views(path, *, exr_linear, _orig=video_io._read_frame_dir_views):
        display, linear = _orig(path, exr_linear=exr_linear)
        if painted.any():
            fill = screen_fill(display[top:bottom, left:right], painted)
            cover(display, fill)
            cover(linear, color_utils.srgb_to_linear(fill))
        return display, linear

    def crop_and_pad(img, h_out, w_out, _orig=video_io.center_pad_to_shape):
        img = img[top:bottom, left:right]
        if img.ndim == 2:  # a hint matte: painted areas are never subject
            img = np.where(painted, np.float32(0), img)
        return _orig(img, h_out, w_out)

    def full_frame(x, meta):
        """Replaces _crop_native_torch: the model's alpha (1 channel) or colour (3) back on an empty full frame."""
        pad_l, _, pad_t, _ = meta["pad"]
        empty = 0.0 if x.shape[1] == 1 else float(  # black after the brightness/contrast adjustment is undone
            color_utils.linear_to_asinh(video_io.apply_linear_adjust(0.0, meta)))
        out = x.new_full((*x.shape[:-2], H, W), empty)
        out[..., top:bottom, left:right] = torch.where(
            kept.to(x.device), x[..., pad_t:pad_t + h, pad_l:pad_l + w], empty)
        return out

    runtime.probe_video_meta = crop_meta(runtime.probe_video_meta)
    runtime.probe_frame_dir_meta = crop_meta(runtime.probe_frame_dir_meta)
    runtime.apply_auto_vram = auto_vram
    video_io.preprocess_video_frame_views = video_views
    video_io._read_frame_dir_views = folder_views
    video_io.center_pad_to_shape = crop_and_pad
    runtime._crop_native_torch = full_frame
    return (f"Exclusion mask: {raster.mean():.1%} of the frame painted out; keyed only the {w}x{h} area at "
            f"x={left}, y={top} of {W}x{H}")
