"""Paper-specific secret-key and permutation-parameter calculations."""

from dataclasses import dataclass
from math import floor
from numbers import Integral, Real
from typing import Literal, Sequence

import numpy as np

from chaotic_maps import generate_chebyshev_sequence


@dataclass(frozen=True)
class SecretKey:
    """Paper keys plus an explicit policy for the paper's inconsistent K ranges.

    ``reproduction`` is the default to preserve the article's reported
    experimental key (K1=65536, K2=65535, K3=65534), despite those values
    falling below the article's separately stated lower bound of 10^5.
    ``declared_paper`` enforces the stated range [10^5, 10^12].
    """

    key_x0: float
    K1: int
    K2: int
    K3: int
    N0: int
    key_range_profile: Literal["reproduction", "declared_paper"] = "reproduction"

    def __post_init__(self) -> None:
        """Validate the paper's required secret-key ranges."""
        if (
            isinstance(self.key_x0, bool)
            or not isinstance(self.key_x0, Real)
            or not np.isfinite(self.key_x0)
            or not -1.0 < float(self.key_x0) < 1.0
        ):
            raise ValueError("key_x0 must be a finite real number in (-1, 1)")

        if self.key_range_profile not in ("reproduction", "declared_paper"):
            raise ValueError("key_range_profile must be 'reproduction' or 'declared_paper'")

        for name, value in (("K1", self.K1), ("K2", self.K2), ("K3", self.K3)):
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value <= 0
                or value > 10**12
            ):
                raise ValueError(f"{name} must be an integer in [1, 10^12]")
            if self.key_range_profile == "declared_paper" and value < 10**5:
                raise ValueError(f"{name} must be an integer in [10^5, 10^12]")

        if (
            isinstance(self.N0, bool)
            or not isinstance(self.N0, Integral)
            or not 1000 <= self.N0 <= 2500
        ):
            raise ValueError("N0 must be an integer in [1000, 2500]")


@dataclass(frozen=True)
class PermutationParameters:
    """The RGB plaintext-related cat-map parameters from the paper."""

    br: int
    ar: int
    bg: int
    ag: int
    bb: int
    ab: int


def generate_paper_chaotic_sequence(
    secret_key: SecretKey, height: int, width: int
) -> np.ndarray:
    """Generate paper-indexed ``xn`` values for an image of *height* by *width*.

    Python ``xn[0]`` represents paper ``xn(1)``.  The first nine values are
    therefore paper ``xn(1)`` through ``xn(9)``.
    """
    _validate_secret_key(secret_key)
    _validate_positive_integer(height, name="height")
    _validate_positive_integer(width, name="width")
    return generate_chebyshev_sequence(
        x0=secret_key.key_x0,
        length=height * width + 9,
        discard=secret_key.N0,
        a=4,
    )


def generate_xnq(xn: Sequence[float] | np.ndarray, secret_key: SecretKey) -> list[int]:
    """Generate the nine integer ``xnq`` values from the first nine ``xn`` values."""
    _validate_secret_key(secret_key)
    if len(xn) < 9:
        raise ValueError("xn must contain at least nine values")

    key_xor = int(secret_key.K1) ^ int(secret_key.K2) ^ int(secret_key.K3)
    xnq: list[int] = []
    for value in xn[:9]:
        if not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("xn values must be finite real numbers")
        xnq.append(key_xor ^ floor(float(value) * 10**15))
    return xnq


def compute_rgb_sums(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> tuple[int, int, int]:
    """Return overflow-safe sums of equally sized two-dimensional RGB channels."""
    _validate_rgb_channels(r, g, b)
    return tuple(sum(int(value) for value in channel.flat) for channel in (r, g, b))  # type: ignore[return-value]


def generate_permutation_parameters(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    xnq: Sequence[int] | np.ndarray,
    secret_key: SecretKey,
) -> PermutationParameters:
    """Calculate the paper's plaintext-related RGB permutation parameters."""
    _validate_secret_key(secret_key)
    sumr, sumg, sumb = compute_rgb_sums(r, g, b)
    _validate_xnq(xnq)
    values = [int(value) for value in xnq]
    key_xor = int(secret_key.K1) ^ int(secret_key.K2) ^ int(secret_key.K3)

    if sumr == 0 and sumg == 0 and sumb == 0:
        br = (values[0] ^ values[1] ^ values[2]) % 256
        bg = (values[3] ^ values[4] ^ values[5]) % 256
        bb = (values[6] ^ values[7] ^ values[8]) % 256
    else:
        br = ((values[0] ^ sumr) + (values[1] ^ sumg) + (values[2] ^ sumb)) % 256
        bg = ((values[3] ^ sumr) + (values[4] ^ sumg) + (values[5] ^ sumb)) % 256
        bb = ((values[6] ^ sumr) + (values[7] ^ sumg) + (values[8] ^ sumb)) % 256

    ar = ((br + 1) * key_xor) % 65536 + 1
    ag = ((bg + 1) * key_xor) % 65536 + 1
    ab = ((bb + 1) * key_xor) % 65536 + 1
    return PermutationParameters(br=br, ar=ar, bg=bg, ag=ag, bb=bb, ab=ab)


def _validate_secret_key(secret_key: SecretKey) -> None:
    """Require a validated ``SecretKey`` instance at public function boundaries."""
    if not isinstance(secret_key, SecretKey):
        raise ValueError("secret_key must be a SecretKey instance")


def _validate_positive_integer(value: int, *, name: str) -> None:
    """Validate an image dimension."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_rgb_channels(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> None:
    """Validate equally shaped two-dimensional RGB channel arrays."""
    for name, channel in (("r", r), ("g", g), ("b", b)):
        if not isinstance(channel, np.ndarray) or channel.ndim != 2:
            raise ValueError(f"{name} must be a 2D NumPy array")
    if r.shape != g.shape or r.shape != b.shape:
        raise ValueError("r, g, and b must have the same shape")


def _validate_xnq(xnq: Sequence[int] | np.ndarray) -> None:
    """Validate the nine integer values required by the parameter equations."""
    if len(xnq) != 9:
        raise ValueError("xnq must contain exactly nine integer values")
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in xnq):
        raise ValueError("xnq must contain exactly nine integer values")
