import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from key_generation import PermutationParameters
from permutation import (
    cat_map_target_position,
    inverse_permute_channel,
    inverse_permute_rgb_channels,
    permute_channel,
    permute_rgb_channels,
)


def _sequential_reference(channel: np.ndarray, a: int, b: int) -> np.ndarray:
    """Independently reproduce the required immediate forward-scan swaps."""
    height, width = channel.shape
    result = channel.copy()
    for row in range(height):
        for col in range(width):
            x = row + 1
            y = col + 1
            target_row = (x + (b + 1) * y) % height
            target_col = (a * x + (a * (b + 1) + 1) * y) % width
            result[row, col], result[target_row, target_col] = (
                result[target_row, target_col],
                result[row, col],
            )
    return result


def test_cat_map_target_position_matches_manual_equation() -> None:
    """The one-based paper equation maps correctly on a non-square image."""
    row, col, height, width, a, b = 1, 3, 3, 5, 7, 2
    x, y = row + 1, col + 1
    expected = (
        (x + (b + 1) * y) % height,
        (a * x + (a * (b + 1) + 1) * y) % width,
    )

    assert cat_map_target_position(row, col, height, width, a, b) == expected


def test_target_position_remains_inside_bounds() -> None:
    """Every tested target coordinate belongs to its non-square image."""
    height, width = 3, 5
    for row in range(height):
        for col in range(width):
            target_row, target_col = cat_map_target_position(row, col, height, width, a=4, b=9)
            assert 0 <= target_row < height
            assert 0 <= target_col < width


def test_permutation_preserves_values_and_shape() -> None:
    """The sequential swapping operation only relocates pixels."""
    channel = np.arange(12, dtype=np.uint8).reshape(3, 4)
    result = permute_channel(channel, a=3, b=5)

    assert result.shape == channel.shape
    assert np.array_equal(np.sort(result.ravel()), np.sort(channel.ravel()))


def test_permute_channel_does_not_modify_input() -> None:
    """Permutation works on a copy rather than the source channel."""
    channel = np.arange(9, dtype=np.uint8).reshape(3, 3)
    original = channel.copy()

    permute_channel(channel, a=4, b=2)

    assert np.array_equal(channel, original)


def test_permutation_uses_sequential_immediate_swaps() -> None:
    """The implementation matches an independent nested-loop swap trace."""
    channel = np.arange(15, dtype=np.uint8).reshape(3, 5)
    a, b = 4, 2

    assert np.array_equal(permute_channel(channel, a, b), _sequential_reference(channel, a, b))


def test_non_square_channel_permutation() -> None:
    """A 3-by-5 channel permutes without changing its dimensions or values."""
    channel = np.arange(15, dtype=np.uint8).reshape(3, 5)
    result = permute_channel(channel, a=6, b=1)

    assert result.shape == (3, 5)
    assert np.array_equal(np.sort(result.ravel()), np.sort(channel.ravel()))


@pytest.mark.parametrize("channel", [np.zeros(5), np.zeros((2, 2, 1))])
def test_invalid_channel_shapes_are_rejected(channel: np.ndarray) -> None:
    with pytest.raises(ValueError):
        permute_channel(channel, a=4, b=1)


@pytest.mark.parametrize(
    "arguments",
    [
        (-1, 0, 2, 3, 4, 1),
        (2, 0, 2, 3, 4, 1),
        (0, -1, 2, 3, 4, 1),
        (0, 3, 2, 3, 4, 1),
        (0, 0, 0, 3, 4, 1),
        (0, 0, 2, 0, 4, 1),
        (0.5, 0, 2, 3, 4, 1),
        (True, 0, 2, 3, 4, 1),
        (0, False, 2, 3, 4, 1),
    ],
)
def test_invalid_target_position_arguments_are_rejected(arguments: tuple[object, ...]) -> None:
    with pytest.raises(ValueError):
        cat_map_target_position(*arguments)  # type: ignore[arg-type]


def test_rgb_parameter_mapping() -> None:
    """Each RGB channel receives its specified (a, b) parameter pair."""
    r = np.arange(9, dtype=np.uint8).reshape(3, 3)
    g = (np.arange(9, dtype=np.uint8) + 20).reshape(3, 3)
    b = (np.arange(9, dtype=np.uint8) + 40).reshape(3, 3)
    parameters = PermutationParameters(br=1, ar=2, bg=3, ag=4, bb=5, ab=6)

    result = permute_rgb_channels(r, g, b, parameters)
    expected = (
        permute_channel(r, a=parameters.ar, b=parameters.br),
        permute_channel(g, a=parameters.ag, b=parameters.bg),
        permute_channel(b, a=parameters.ab, b=parameters.bb),
    )

    assert all(np.array_equal(actual, wanted) for actual, wanted in zip(result, expected))


@pytest.mark.parametrize(
    "r, g, b, parameters",
    [
        (np.zeros((2, 2)), np.zeros((2, 3)), np.zeros((2, 2)), PermutationParameters(1, 2, 3, 4, 5, 6)),
        (np.zeros((2, 2, 1)), np.zeros((2, 2, 1)), np.zeros((2, 2, 1)), PermutationParameters(1, 2, 3, 4, 5, 6)),
        (np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), object()),
    ],
)
def test_rgb_input_validation(
    r: np.ndarray, g: np.ndarray, b: np.ndarray, parameters: object
) -> None:
    with pytest.raises(ValueError):
        permute_rgb_channels(r, g, b, parameters)  # type: ignore[arg-type]


@pytest.mark.parametrize("a, b", [(4, 1), (7, 5)])
def test_channel_round_trip_on_non_square_channel(a: int, b: int) -> None:
    """Reverse scanning precisely undoes forward sequential swapping."""
    original = np.arange(15, dtype=np.uint8).reshape(3, 5)
    encrypted = permute_channel(original, a, b)
    recovered = inverse_permute_channel(encrypted, a, b)

    assert np.array_equal(recovered, original)


def test_rgb_round_trip() -> None:
    """Reverse RGB channel permutations recover all three original channels."""
    r = np.arange(15, dtype=np.uint8).reshape(3, 5)
    g = (np.arange(15, dtype=np.uint8) + 30).reshape(3, 5)
    b = (np.arange(15, dtype=np.uint8) + 60).reshape(3, 5)
    parameters = PermutationParameters(br=1, ar=4, bg=3, ag=7, bb=5, ab=6)

    encrypted = permute_rgb_channels(r, g, b, parameters)
    recovered = inverse_permute_rgb_channels(*encrypted, parameters)

    assert np.array_equal(recovered[0], r)
    assert np.array_equal(recovered[1], g)
    assert np.array_equal(recovered[2], b)
