"""Sequential extended-Arnold-map permutation functions."""

from numbers import Integral

import numpy as np

from key_generation import PermutationParameters


def cat_map_target_position(
    row: int,
    col: int,
    height: int,
    width: int,
    a: int,
    b: int,
) -> tuple[int, int]:
    """Return the zero-based target coordinate from the paper's Arnold map.

    The map itself is evaluated in the paper's one-based ``(x, y)``
    coordinates, then converted back to Python ``(row, col)`` coordinates.
    """
    _validate_target_arguments(row, col, height, width, a, b)

    x = row + 1
    y = col + 1
    x_target = (x + (b + 1) * y) % height + 1
    y_target = (a * x + (a * (b + 1) + 1) * y) % width + 1
    return x_target - 1, y_target - 1


def permute_channel(channel: np.ndarray, a: int, b: int) -> np.ndarray:
    """Sequentially permute a channel using immediate forward-scan swaps."""
    _validate_channel(channel)
    _validate_integer(a, name="a")
    _validate_integer(b, name="b")

    height, width = channel.shape
    working = channel.copy()
    b_offset = b + 1
    second_coefficient = a * b_offset + 1
    for row in range(height):
        x = row + 1
        for col in range(width):
            y = col + 1
            # Inline the already-validated coordinate transform here. This is
            # exactly cat_map_target_position's map, without revalidating six
            # scalar arguments for every pixel in the image.
            target_row = (x + b_offset * y) % height
            target_col = (a * x + second_coefficient * y) % width
            working[row, col], working[target_row, target_col] = (
                working[target_row, target_col],
                working[row, col],
            )
    return working


def inverse_permute_channel(channel: np.ndarray, a: int, b: int) -> np.ndarray:
    """Reverse a channel permutation by applying the same swaps in reverse order."""
    _validate_channel(channel)
    _validate_integer(a, name="a")
    _validate_integer(b, name="b")

    height, width = channel.shape
    working = channel.copy()
    for row in range(height - 1, -1, -1):
        for col in range(width - 1, -1, -1):
            target_row, target_col = cat_map_target_position(row, col, height, width, a, b)
            working[row, col], working[target_row, target_col] = (
                working[target_row, target_col],
                working[row, col],
            )
    return working


def permute_rgb_channels(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    parameters: PermutationParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sequentially permute RGB channels with their respective paper parameters."""
    _validate_rgb_inputs(r, g, b, parameters)
    return (
        permute_channel(r, a=parameters.ar, b=parameters.br),
        permute_channel(g, a=parameters.ag, b=parameters.bg),
        permute_channel(b, a=parameters.ab, b=parameters.bb),
    )


def inverse_permute_rgb_channels(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    parameters: PermutationParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reverse the sequential permutation of each RGB channel."""
    _validate_rgb_inputs(r, g, b, parameters)
    return (
        inverse_permute_channel(r, a=parameters.ar, b=parameters.br),
        inverse_permute_channel(g, a=parameters.ag, b=parameters.bg),
        inverse_permute_channel(b, a=parameters.ab, b=parameters.bb),
    )


def _validate_target_arguments(
    row: int, col: int, height: int, width: int, a: int, b: int
) -> None:
    """Validate coordinates, dimensions, and map parameters."""
    _validate_integer(row, name="row")
    _validate_integer(col, name="col")
    _validate_integer(height, name="height")
    _validate_integer(width, name="width")
    _validate_integer(a, name="a")
    _validate_integer(b, name="b")
    if height <= 0:
        raise ValueError("height must be a positive integer")
    if width <= 0:
        raise ValueError("width must be a positive integer")
    if not 0 <= row < height:
        raise ValueError("row must satisfy 0 <= row < height")
    if not 0 <= col < width:
        raise ValueError("col must satisfy 0 <= col < width")


def _validate_integer(value: int, *, name: str) -> None:
    """Validate an integer while excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")


def _validate_channel(channel: np.ndarray) -> None:
    """Validate one two-dimensional NumPy channel array."""
    if not isinstance(channel, np.ndarray) or channel.ndim != 2:
        raise ValueError("channel must be a 2D NumPy array")


def _validate_rgb_inputs(
    r: np.ndarray, g: np.ndarray, b: np.ndarray, parameters: PermutationParameters
) -> None:
    """Validate RGB channel compatibility and the parameter container."""
    _validate_channel(r)
    _validate_channel(g)
    _validate_channel(b)
    if r.shape != g.shape or r.shape != b.shape:
        raise ValueError("r, g, and b must have identical shapes")
    if not isinstance(parameters, PermutationParameters):
        raise ValueError("parameters must be a PermutationParameters instance")
