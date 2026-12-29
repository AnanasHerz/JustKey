import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
# The only footage allowed in tests. The file on disk is "Sample.mov".
SAMPLE = next((p for p in (REPO / "sample.mov", REPO / "Sample.mov") if p.exists()), REPO / "Sample.mov")
TEST_OUT = REPO / "gui_test_output"  # gitignored


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs the CUDA GPU and model weights (slow)")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    from justkey_gui import theme
    app = QApplication.instance() or QApplication([])
    theme.install(app)  # test the look that ships
    yield app


@pytest.fixture
def sample() -> Path:
    if not SAMPLE.exists():
        pytest.skip("sample.mov not found")
    return SAMPLE


@pytest.fixture
def out_dir(request) -> Path:
    d = TEST_OUT / request.node.name
    d.mkdir(parents=True, exist_ok=True)
    return d
