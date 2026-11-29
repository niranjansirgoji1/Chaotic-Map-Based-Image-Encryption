"""Chebyshev chaotic-map utilities."""

from numbers import Integral, Real

import numpy as np


def chebyshev_next(x: float, a: int = 4) -> float:
    """Return the next Chebyshev-map state, ``cos(a * arccos(x))``.

    Parameters are validated so that the inverse cosine is evaluated only for
    finite real states in its domain.
    """
    _validate_map_parameter(a)
    _validate_state(x, name="x", allow_endpoints=True)
    return float(np.cos(a * np.arccos(x)))


def generate_chebyshev_sequence(
    x0: float,
    length: int,
    discard: int = 0,
    a: int = 4,
) -> np.ndarray:
    """Generate Chebyshev-map values after optionally discarding early states.

    ``x0`` is used only as the initial state: the returned sequence begins at
    ``x1``.  When ``discard`` is non-zero, values ``x1`` through
    ``x_discard`` are omitted from the result.
    """
    _validate_state(x0, name="x0", allow_endpoints=False)
    _validate_positive_integer(length, name="length")
    _validate_non_negative_integer(discard, name="discard")
    _validate_map_parameter(a)

    state = float(x0)
    for _ in range(discard):
        state = _next_iterated_state(state, a)

    sequence = np.empty(length, dtype=np.float64)
    for index in range(length):
        state = _next_iterated_state(state, a)
        sequence[index] = state
    return sequence


def _next_iterated_state(state: float, a: int) -> float:
    """Advance one state, tolerating only rounding error at domain edges."""
    tolerance = 32 * np.finfo(np.float64).eps
    if state < -1.0 or state > 1.0:
        if state < -1.0 - tolerance or state > 1.0 + tolerance:
            raise RuntimeError("Chebyshev iteration left the valid [-1, 1] domain")
        state = float(np.clip(state, -1.0, 1.0))
    return chebyshev_next(state, a)


def _validate_state(value: float, *, name: str, allow_endpoints: bool) -> None:
    """Validate a finite real Chebyshev-map state."""
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")

    value = float(value)
    if allow_endpoints:
        valid = -1.0 <= value <= 1.0
        description = "within [-1, 1]"
    else:
        valid = -1.0 < value < 1.0
        description = "strictly inside (-1, 1)"
    if not valid:
        raise ValueError(f"{name} must be {description}")


def _validate_positive_integer(value: int, *, name: str) -> None:
    """Validate a strictly positive integer argument."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_non_negative_integer(value: int, *, name: str) -> None:
    """Validate a non-negative integer argument."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_map_parameter(a: int) -> None:
    """Validate the Chebyshev-map degree."""
    if isinstance(a, bool) or not isinstance(a, Integral) or a < 2:
        raise ValueError("a must be an integer greater than or equal to 2")
