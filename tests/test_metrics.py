import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import (
    calculate_adjacent_pixel_correlation,
    calculate_entropy,
    calculate_histogram,
    calculate_histogram_variance,
    calculate_mse,
    calculate_npcr,
    calculate_psnr,
    calculate_uaci,
)


def test_histogram_counts_and_bin_count() -> None:
    histogram = calculate_histogram(np.array([[0, 1, 1], [2, 255, 255]], dtype=np.uint8))

    assert histogram.shape == (256,)
    assert np.issubdtype(histogram.dtype, np.integer)
    assert histogram[0] == 1
    assert histogram[1] == 2
    assert histogram[2] == 1
    assert histogram[255] == 2


def test_histogram_variance_uses_all_256_bins() -> None:
    expected = (
        (2 - 3 / 256) ** 2
        + (1 - 3 / 256) ** 2
        + 254 * (3 / 256) ** 2
    ) / 256

    assert calculate_histogram_variance(np.array([0, 0, 1], dtype=np.uint8)) == pytest.approx(expected)


def test_histogram_variance_is_zero_for_flat_histogram() -> None:
    assert calculate_histogram_variance(np.arange(256, dtype=np.uint8)) == 0.0


@pytest.mark.parametrize(
    "channel",
    [np.array([256]), np.array([-1]), np.array([1.5]), np.array([]), [0, 1]],
)
def test_histogram_rejects_invalid_input(channel: object) -> None:
    with pytest.raises(ValueError):
        calculate_histogram(channel)  # type: ignore[arg-type]


def test_entropy_for_constant_uniform_and_two_value_channels() -> None:
    assert calculate_entropy(np.zeros((2, 2), dtype=np.uint8)) == 0.0
    assert calculate_entropy(np.arange(256, dtype=np.uint8)) == pytest.approx(8.0)
    assert calculate_entropy(np.array([0, 0, 1, 1], dtype=np.uint8)) == pytest.approx(1.0)


def test_entropy_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        calculate_entropy(np.array([0.25]))


@pytest.mark.parametrize("direction", ["horizontal", "vertical", "diagonal", "anti_diagonal"])
def test_adjacent_correlation_matches_independent_formula(direction: str) -> None:
    channel = np.array([[1, 2, 4], [3, 5, 8], [6, 9, 13]], dtype=np.uint8)
    if direction == "horizontal":
        first, second = channel[:, :-1].ravel(), channel[:, 1:].ravel()
    elif direction == "vertical":
        first, second = channel[:-1, :].ravel(), channel[1:, :].ravel()
    elif direction == "diagonal":
        first, second = channel[:-1, :-1].ravel(), channel[1:, 1:].ravel()
    else:
        first, second = channel[:-1, 1:].ravel(), channel[1:, :-1].ravel()
    expected = np.corrcoef(first, second)[0, 1]

    assert calculate_adjacent_pixel_correlation(channel, direction) == pytest.approx(expected)


@pytest.mark.parametrize(
    "channel, direction",
    [
        (np.arange(4), "horizontal"),
        (np.array([[1]]), "horizontal"),
        (np.ones((2, 2)), "vertical"),
        (np.arange(4).reshape(2, 2), "unknown"),
        (np.arange(4).reshape(2, 2), "anti-diagonal"),
    ],
)
def test_adjacent_correlation_rejects_invalid_cases(channel: np.ndarray, direction: str) -> None:
    with pytest.raises(ValueError):
        calculate_adjacent_pixel_correlation(channel, direction)


def test_npcr_for_identical_all_different_and_partial_arrays() -> None:
    first = np.array([0, 1, 2, 3], dtype=np.uint8)
    assert calculate_npcr(first, first.copy()) == 0.0
    assert calculate_npcr(first, np.array([4, 5, 6, 7], dtype=np.uint8)) == 100.0
    assert calculate_npcr(first, np.array([0, 9, 2, 8], dtype=np.uint8)) == 50.0


@pytest.mark.parametrize("first, second", [(np.zeros(2), np.zeros(3)), (np.array([]), np.array([]))])
def test_npcr_rejects_shape_mismatch_and_empty_arrays(first: np.ndarray, second: np.ndarray) -> None:
    with pytest.raises(ValueError):
        calculate_npcr(first, second)


def test_uaci_known_value_and_uint8_subtraction_safety() -> None:
    first = np.array([0, 255], dtype=np.uint8)
    second = np.array([255, 0], dtype=np.uint8)

    assert calculate_uaci(first, first) == 0.0
    assert calculate_uaci(first, second) == pytest.approx(100.0)


def test_uaci_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        calculate_uaci(np.zeros(2), np.zeros(3))


def test_mse_known_value_and_uint8_subtraction_safety() -> None:
    first = np.array([0, 255], dtype=np.uint8)
    second = np.array([255, 0], dtype=np.uint8)

    assert calculate_mse(first, first) == 0.0
    assert calculate_mse(first, second) == pytest.approx(255.0**2)


def test_mse_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        calculate_mse(np.zeros(2), np.zeros(3))


def test_psnr_for_identical_and_known_arrays() -> None:
    first = np.array([0, 0], dtype=np.uint8)
    second = np.array([0, 255], dtype=np.uint8)
    expected = 10 * np.log10((255**2) / ((255.0**2) / 2))

    assert calculate_psnr(first, first) == float("inf")
    assert calculate_psnr(first, second) == pytest.approx(expected)


@pytest.mark.parametrize("first, second", [(np.array([256]), np.array([0])), (np.array([0]), np.array([-1]))])
def test_psnr_rejects_values_outside_byte_range(first: np.ndarray, second: np.ndarray) -> None:
    with pytest.raises(ValueError):
        calculate_psnr(first, second)
