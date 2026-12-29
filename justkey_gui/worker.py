"""Render worker: runs infer.py in its own process and reports JSON lines.

    python -m justkey_gui.worker job.json      # job.json = {"argv": [...infer.py args...]}

The protocol goes to a private copy of the original stdout; fd 1 is then pointed
at stderr so prints from C code or ffmpeg children can't corrupt it. Python
prints are tapped line by line, forwarded as "log" events and parsed into
stage / progress / warning events. Exit code: 0 done, 1 error, 130 cancelled.
"""
from __future__ import annotations

import io
import json
import os
import re
import runpy
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

from justkey_gui import exclusion, options

PROBED = re.compile(r"probed (\d+) frames")
WINDOWS = re.compile(r"windows=(\d+)")
WINDOW = re.compile(r"window (\d+)/(\d+)")


class JobCancelled(BaseException):
    """Raised in the main thread on SIGTERM so infer.py's finally blocks still run."""


def clip_name(path) -> str:
    """Mirror of corridorkey.video_io.raw_clip_name (importing that pulls in torch)."""
    norm = os.path.normpath(str(path))
    name = os.path.splitext(os.path.basename(norm))[0]
    if name.lower() in {"input", "frames", "rgb"}:
        return os.path.basename(os.path.dirname(norm)) or name
    return name


def arg_value(argv: list[str], flag: str, default=None):
    i = argv.index(flag) + 1 if flag in argv else 0
    return argv[i] if 0 < i < len(argv) else default


class Reporter:
    """Writes protocol events and turns infer.py's prints into progress."""

    def __init__(self, out, low_vram: bool):
        self.out, self.low_vram = out, low_vram
        self.lock = threading.RLock()
        self.counting = False          # True once write_many is wrapped
        self.total = None
        self.window, self.windows, self.t_windows = 0, None, None
        self.counts: dict[int, int] = {}
        self.done, self.done0, self.t_frames = 0, 0, None
        self.finishing = False

    def emit(self, event: str, **kw):
        with self.lock:
            self.out.write(json.dumps({"event": event, **kw}) + "\n")
            self.out.flush()

    def stage(self, stage: str, message: str):
        self.emit("stage", stage=stage, message=message)

    def line(self, text: str):
        self.emit("log", line=text)
        s = text.strip()
        if s.startswith("Loading CorridorKey"):
            self.stage("loading", "Loading the model")
        elif m := PROBED.search(s):
            self.total = int(m[1])
            self.stage("probing", f"Reading the clip ({self.total} frames)")
            self.progress()
        elif s.startswith("Auto VRAM"):
            self.low_vram = "low_vram=True" in s
        elif "[WARNING]" in s:
            self.emit("warning", message=s.split("[WARNING]", 1)[1].strip())
        elif "prepass" in s:
            self.stage("prepass", "Preparing features (" + s.split(":", 1)[0] + ")")
        elif s.startswith("Hann stage1"):
            m = WINDOWS.search(s)
            self.windows = int(m[1]) if m else None
            self.t_windows = time.monotonic()
            self.stage("keying", "Keying")
        elif m := WINDOW.match(s):
            self.window, self.windows = int(m[1]), int(m[2])
            self.progress()

    def frames_written(self, writer, n: int):
        with self.lock:
            # Each output (alpha, fg, ...) gets the same frames: count the furthest writer.
            c = self.counts[id(writer)] = self.counts.get(id(writer), 0) + n
            if c <= self.done:
                return
            if self.t_frames is None:
                self.t_frames, self.done0 = time.monotonic(), c
            self.done = c
            self.progress()

    def progress(self):
        with self.lock:
            now, total = time.monotonic(), self.total
            wfrac = self.window / self.windows if self.windows else 0.0
            if not self.counting:
                self.done = int((total or 0) * wfrac)
            ffrac = min(1.0, self.done / total) if total else 0.0
            fps = eta = None
            if self.t_frames is not None and self.done > self.done0 and now > self.t_frames:
                fps = (self.done - self.done0) / (now - self.t_frames)
                eta = max(0.0, (total - self.done) / fps) if total else None
            elif self.window and self.t_windows and not self.low_vram and now > self.t_windows:
                eta = (self.windows - self.window) * (now - self.t_windows) / self.window
            # Low-VRAM writes frames only in a second pass after the stage-1 windows.
            fraction = ffrac if self.counting and not self.low_vram else wfrac
            if self.counting and self.low_vram:
                fraction = (wfrac + ffrac) / 2
            self.emit("progress", done=self.done, total=total, fraction=round(fraction, 4),
                      eta_s=None if eta is None else round(eta, 1),
                      fps=None if fps is None else round(fps, 3),
                      window=self.window, windows=self.windows)
            if total and self.done >= total and not self.finishing:
                self.finishing = True
                self.stage("finishing", "Finishing the output files")


class LineTap(io.TextIOBase):
    """sys.stdout replacement that hands each complete line to the Reporter."""
    encoding = "utf-8"

    def __init__(self, rep: Reporter):
        self.rep, self.buf = rep, ""

    def writable(self):
        return True

    def write(self, s):
        with self.rep.lock:
            *lines, self.buf = (self.buf + s).split("\n")
            for ln in lines:
                self.rep.line(ln.rstrip("\r"))
        return len(s)

    def fileno(self):
        return 1  # now points at stderr

    def drain(self):
        with self.rep.lock:
            if self.buf:
                self.rep.line(self.buf)
                self.buf = ""


def patch_writers(rep: Reporter) -> bool:
    """Count frames as infer.py hands them to the output writers (this process only)."""
    try:
        from corridorkey import video_io
        classes = [video_io.ThreadedVideoWriter, video_io.ExrSequenceWriter]
        for cls in classes:
            def write_many(self, frames, _orig=cls.write_many):
                _orig(self, frames)
                rep.frames_written(self, len(frames))
            cls.write_many = write_many
        return True
    except Exception as e:  # upstream renamed things: fall back to "window i/N" parsing
        rep.emit("log", line=f"[justkey] frame counting unavailable ({e}); using window progress")
        return False


def use_prores(rep: Reporter, quality: int) -> None:
    """With --ffmpeg_codec prores_ks, write the movies as ProRes 4444 .mov (infer.py can only put it in .mp4).
    The cutout is ProRes in infer.py too; it gets the same quality and an 8-bit alpha (a matte needs no more)."""
    try:
        import subprocess
        from corridorkey import video_io
        W = video_io.ThreadedVideoWriter
        orig = W._start  # fails here, not mid-render, if upstream renamed it

        # shortcut: mirrors upstream ThreadedVideoWriter._start with the codec swapped; re-check after upstream merges
        def _start(self):
            if self.channels != 4 and self.cfg.codec != "prores_ks":
                return orig(self)  # H.264/H.265 .mp4, as infer.py writes it
            video_io.require_ffmpeg(self.cfg.ffmpeg_bin)
            self.path = str(Path(self.path).with_suffix(".mov"))
            alpha = self.channels == 4
            w, h = self.size
            trc = "iec61966-2-1" if self.color_trc is None else self.color_trc
            self.proc = subprocess.Popen([
                self.cfg.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-nostats",
                "-f", "rawvideo", "-pix_fmt", "bgra64le" if alpha else "bgr48le",
                "-s:v", f"{w}x{h}", "-r", f"{self.fps:.8f}", "-i", "pipe:0", "-an",
                "-c:v", "prores_ks", "-profile:v", "4", "-qscale:v", str(quality),
                *(["-alpha_bits", "8", "-pix_fmt", "yuva444p10le"] if alpha else ["-pix_fmt", "yuv444p10le"]),
                "-threads", str(max(1, self.cfg.threads)),
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", trc,
                "-movflags", "+write_colr", self.path], stdin=subprocess.PIPE)
            self.thread.start()

        W._start = _start
    except Exception as e:  # upstream changed the writer: keep its own codec rather than fail the render
        rep.emit("log", line=f"[justkey] ProRes output unavailable ({e}); using infer.py's default codec")


def classify(e: BaseException, cancelled: bool, auto_memory: bool) -> tuple[str, str]:
    msg = str(e).strip() or type(e).__name__
    low = msg.lower()
    if cancelled or isinstance(e, JobCancelled):
        return "cancelled", "The render was cancelled."
    if isinstance(e, MemoryError) or "OutOfMemory" in type(e).__name__ or "out of memory" in low:
        if auto_memory:
            return "oom", ("The GPU ran out of memory. Close other programs that use the GPU, lower the processing "
                           "scale, or set Memory mode to Manual with a smaller window size, then retry.")
        return "oom", ("The GPU ran out of memory. Set Memory mode to Auto, turn on Low-VRAM mode, "
                       "use a smaller window size, or lower the processing scale, then retry.")
    if "cuda" in low and any(k in low for k in ("requires a cuda", "not available", "no cuda", "driver")):
        return "no_cuda", ("No usable NVIDIA GPU was found. CorridorKey needs a CUDA GPU: check that "
                           "the NVIDIA driver is installed and working (nvidia-smi), then retry.")
    if "ffmpeg" in low or isinstance(e, BrokenPipeError):
        if isinstance(e, FileNotFoundError):
            return "ffmpeg", ("ffmpeg could not be found. Install it (sudo apt install ffmpeg) or set "
                              "'ffmpeg program' under System & Paths.")
        return "ffmpeg", (f"ffmpeg failed while reading or writing video ({msg}). Check the input clip "
                          "and the Video Encoding settings (codec, pixel format).")
    if isinstance(e, FileNotFoundError):
        return "missing_file", (f"A required file is missing ({msg}). Check the input clip, hint files "
                                "and model weights (weights/corridorkey_v2.safetensors).")
    return "other", f"The render failed: {msg}. See Details for the full log."


def main() -> int:
    try:
        os.setsid()  # own process group, so the GUI can kill ffmpeg children too
    except OSError:
        pass
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    spec = json.loads(Path(sys.argv[1]).read_text())
    args = [str(a) for a in spec["argv"]]
    rep = Reporter(out, low_vram="--low_vram" in args)
    tap = sys.stdout = LineTap(rep)
    rep.emit("started", pid=os.getpid())

    cancelled = False

    def on_term(signum, frame):
        nonlocal cancelled
        if not cancelled:
            cancelled = True
            raise JobCancelled()

    t0 = time.time()
    code = 0
    signal.signal(signal.SIGTERM, on_term)
    try:
        rep.counting = patch_writers(rep)
        use_prores(rep, spec.get("prores_quality") or options.BY_DEST["prores_quality"].default)
        note = exclusion.install(spec["exclusion"]) if spec.get("exclusion") else None
        if note:
            print(note)
        script = os.environ.get("JUSTKEY_INFER_SCRIPT") or str(options.INFER_SCRIPT)
        os.chdir(options.REPO_ROOT)
        sys.argv = [script, *args]
        sys.path.insert(0, str(Path(script).resolve().parent))
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as e:
            if e.code not in (None, 0):
                raise RuntimeError(f"infer.py stopped with exit code {e.code} (see the log)") from None
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        tap.drain()
        out_dir = Path(arg_value(args, "--output_dir", "."))
        clip = clip_name(arg_value(args, "--input", ""))
        settings = out_dir / f"{clip}_settings.txt"
        if note and settings.exists():
            with settings.open("a") as f:
                f.write(note + "\n")
        def mtime(p):
            return max([p.stat().st_mtime] + ([f.stat().st_mtime for f in p.iterdir()] if p.is_dir() else []))
        outputs = sorted(str(p) for p in out_dir.iterdir()
                         if p.name.startswith(clip + "_") and mtime(p) >= t0 - 1) \
            if out_dir.is_dir() else []
        rep.emit("done", outputs=outputs, seconds=round(time.time() - t0, 1))
    except BaseException as e:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        tap.drain()
        kind, message = classify(e, cancelled, auto_memory="--hann_chunk" not in args)
        rep.emit("error", kind=kind, message=message, detail=traceback.format_exc())
        code = 130 if kind == "cancelled" else 1
    out.flush()
    sys.stderr.flush()
    return code


if __name__ == "__main__":
    # os._exit: don't hang on writer threads a cancelled run left behind.
    os._exit(main())
