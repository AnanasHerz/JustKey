import subprocess
import sys

import pytest

from justkey_gui import gpu
from justkey_gui.gpu import ClipInfo, GpuInfo

RTX3060 = GpuInfo(0, "NVIDIA GeForce RTX 3060", 12288, 11386)
SAMPLE_CLIP = ClipInfo(2560, 1440, 526, 60.0)


def test_detect_gpus_parses_nvidia_smi(monkeypatch):
    text = "0, NVIDIA GeForce RTX 3060, 12288, 11386\n1, Odd, Name, 8192, 100\n\n2, Broken, [N/A], [N/A]\n"
    monkeypatch.setattr(gpu.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=text, stderr=""))
    assert gpu.detect_gpus() == [RTX3060, GpuInfo(1, "Odd, Name", 8192, 100)]


def test_detect_gpus_without_nvidia_smi(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(gpu.subprocess, "run", missing)
    assert gpu.detect_gpus() == []


def test_probe_sample(sample):
    c = gpu.probe_clip(str(sample))
    assert (c.width, c.height) == (2560, 1440)
    assert abs(c.frames - 526) <= 1
    assert c.fps == pytest.approx(60.0)


def test_probe_frame_folder_and_failures(sample, out_dir):
    import cv2
    cap = cv2.VideoCapture(str(sample))
    for i in range(2):
        ok, frame = cap.read()
        assert ok
        cv2.imwrite(str(out_dir / f"f{i:04d}.jpg"), frame[::4, ::4])
    cap.release()
    assert gpu.probe_clip(str(out_dir)) == ClipInfo(640, 360, 2, 24.0)
    assert gpu.probe_clip(str(out_dir / "nope.mov")) is None


def test_estimate_matches_runtime_table():
    assert gpu.estimate_peak_gb(0.98, 8, False) == pytest.approx(6.19)
    assert gpu.estimate_peak_gb(3.93, 24, True) == pytest.approx(10.09)


def test_model_input_is_padded():
    assert gpu._model_hw(SAMPLE_CLIP) == (1536, 2560)
    assert gpu._model_hw(SAMPLE_CLIP, 0.5) == (768, 1280)


def test_auto_profile_sample_at_11gb():
    chunk, stride, low, est = gpu.auto_profile(SAMPLE_CLIP, 11.0)
    assert (chunk, stride, low) == (8, 4, False)
    assert est == pytest.approx(9.06, abs=0.01)


def test_fit_warnings():
    manual = {"memory_mode": "manual", "hann_chunk": 80, "hann_stride": 40, "low_vram": False}
    w = gpu.fit_warnings(manual, SAMPLE_CLIP, RTX3060)
    assert len(w) == 1 and "Low-VRAM" in w[0] and "estimated" in w[0]
    assert gpu.fit_warnings({"memory_mode": "auto"}, SAMPLE_CLIP, RTX3060) == []
    assert gpu.fit_warnings({}, None, None) == ["No NVIDIA GPU detected — rendering needs a CUDA GPU."]
    assert gpu.fit_warnings({"model_scale": 1.5}, None, RTX3060)[0].startswith("Processing scale 1.5")
    tiny = GpuInfo(0, "Tiny", 2048, 1024)
    assert "processing scale" in gpu.fit_warnings({"memory_mode": "auto"}, SAMPLE_CLIP, tiny)[0]
    # auto at 11.1 GB picks chunk 8 (needs ~10.3 GB) -> under 1.5 GB headroom
    assert "Refiner batch" in gpu.fit_warnings({"stage2_batch": 4}, SAMPLE_CLIP, RTX3060)[-1]


def test_startup_warnings(monkeypatch):
    monkeypatch.setattr(gpu.shutil, "which", lambda t: None)
    w = gpu.startup_warnings([])
    assert "GPU" in w[0] and any("ffmpeg" in x for x in w)
    monkeypatch.setattr(gpu.shutil, "which", lambda t: "/usr/bin/" + t)
    assert not any("GPU" in x or "ffmpeg" in x for x in gpu.startup_warnings([RTX3060]))
    assert "6 GB" in gpu.startup_warnings([GpuInfo(0, "Small", 4096, 4000)])[0]


def test_does_not_import_torch():
    code = ("import sys; from justkey_gui import gpu; "
            "assert gpu._runtime() is not None; gpu.estimate_peak_gb(1, 8, True); "
            "assert 'torch' not in sys.modules, 'torch imported'")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=gpu.REPO_ROOT)
