import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chaotic_maps import chebyshev_next, generate_chebyshev_sequence


@pytest.mark.parametrize("x", [-0.9, -0.25, 0.0, 0.4, 0.99])
def test_chebyshev_next_matches_equation(x: float) -> None:
    """One map step follows the specified Chebyshev equation."""
    assert chebyshev_next(x, a=4) == pytest.approx(np.cos(4 * np.arccos(x)))


def test_sequence_is_deterministic_and_has_requested_length() -> None:
    """Identical inputs produce identical sequences of the requested size."""
    first = generate_chebyshev_sequence(0.314, length=12, discard=3, a=4)
    second = generate_chebyshev_sequence(0.314, length=12, discard=3, a=4)

    assert np.array_equal(first, second)
    assert len(first) == 12
    assert first.dtype == np.float64


def test_sequence_does_not_include_initial_state() -> None:
    """The first returned state is x1, never x0."""
    x0 = 0.25
    sequence = generate_chebyshev_sequence(x0, length=1)

    assert sequence[0] == pytest.approx(chebyshev_next(x0))
    assert sequence[0] != x0


def test_discard_starts_at_later_position() -> None:
    """Discarded states are omitted before collecting the requested sequence."""
    discard = 4
    full_sequence = generate_chebyshev_sequence(0.123, length=10, discard=0)
    discarded_sequence = generate_chebyshev_sequence(0.123, length=6, discard=discard)

    assert np.array_equal(discarded_sequence, full_sequence[discard:])


def test_generated_values_stay_in_map_domain() -> None:
    """Chebyshev-map values remain bounded by one up to round-off tolerance."""
    sequence = generate_chebyshev_sequence(-0.713, length=1_000, discard=20)

    tolerance = 1e-12
    assert np.all(sequence >= -1.0 - tolerance)
    assert np.all(sequence <= 1.0 + tolerance)


@pytest.mark.parametrize("x0", [-1.0, 1.0, -1.1, 1.1, np.inf, np.nan, "bad"])
def test_invalid_x0_is_rejected(x0: object) -> None:
    """The initial state must be a finite value strictly inside the domain."""
    with pytest.raises(ValueError):
        generate_chebyshev_sequence(x0, length=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("length", [0, -1, 1.5, True])
def test_invalid_length_is_rejected(length: object) -> None:
    """Length must be a positive integer."""
    with pytest.raises(ValueError):
        generate_chebyshev_sequence(0.2, length=length)  # type: ignore[arg-type]


@pytest.mark.parametrize("discard", [-1, 1.5, True])
def test_invalid_discard_is_rejected(discard: object) -> None:
    """Discard must be a non-negative integer."""
    with pytest.raises(ValueError):
        generate_chebyshev_sequence(0.2, length=1, discard=discard)  # type: ignore[arg-type]


@pytest.mark.parametrize("a", [1, 0, -2, 2.5, True])
def test_invalid_a_is_rejected(a: object) -> None:
    """The map degree must be an integer of at least two."""
    with pytest.raises(ValueError):
        generate_chebyshev_sequence(0.2, length=1, a=a)  # type: ignore[arg-type]
