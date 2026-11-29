import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visualization import save_rgb_histogram


def test_save_rgb_histogram_creates_nonempty_figure(tmp_path: Path) -> None:
    """A report-ready RGB histogram figure is written to its requested path."""
    image = np.array([[[0, 1, 2], [255, 128, 64]]], dtype=np.uint8)
    output_path = tmp_path / "figures" / "histogram.png"

    result = save_rgb_histogram(image, output_path, "Test RGB histogram")

    assert result == output_path
    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_save_rgb_histogram_rejects_invalid_rgb_shape(tmp_path: Path) -> None:
    """Histogram plotting relies on the same three-channel RGB image shape."""
    with pytest.raises(ValueError):
        save_rgb_histogram(np.zeros((2, 2), dtype=np.uint8), tmp_path / "histogram.png", "Invalid")
