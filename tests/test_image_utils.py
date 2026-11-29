import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from image_utils import combine_rgb, load_rgb_image, save_rgb_image, split_rgb


def test_split_and_combine_reconstructs_image_without_modifying_input() -> None:
    """Split RGB channels can be recombined into the original image."""
    original = np.array(
        [
            [[1, 2, 3], [4, 5, 6]],
            [[7, 8, 9], [10, 11, 12]],
        ],
        dtype=np.uint8,
    )
    original_before = original.copy()

    r, g, b = split_rgb(original)
    reconstructed = combine_rgb(r, g, b)

    assert np.array_equal(original, reconstructed)
    assert np.array_equal(original, original_before)


@pytest.mark.parametrize(
    "invalid_image",
    [np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 2, 4), dtype=np.uint8)],
)
def test_split_rgb_rejects_invalid_shapes(invalid_image: np.ndarray) -> None:
    """Only three-channel image arrays can be split."""
    with pytest.raises(ValueError, match="shape"):
        split_rgb(invalid_image)


def test_combine_rgb_rejects_different_channel_shapes() -> None:
    """RGB channels must have matching dimensions."""
    r = np.zeros((2, 2), dtype=np.uint8)
    g = np.zeros((2, 3), dtype=np.uint8)
    b = np.zeros((2, 2), dtype=np.uint8)

    with pytest.raises(ValueError, match="same shape"):
        combine_rgb(r, g, b)


def test_save_and_load_rgb_png(tmp_path) -> None:
    """Saving then loading a PNG preserves RGB pixels and array metadata."""
    original = np.array([[[255, 0, 10], [0, 128, 255]]], dtype=np.uint8)
    image_path = tmp_path / "nested" / "image.png"

    save_rgb_image(original, image_path)
    loaded = load_rgb_image(image_path)

    assert image_path.exists()
    assert loaded.shape == (1, 2, 3)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, original)
