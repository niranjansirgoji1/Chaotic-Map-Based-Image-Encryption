import sys
from math import floor
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chaotic_maps import generate_chebyshev_sequence
from key_generation import (
    PermutationParameters,
    SecretKey,
    compute_rgb_sums,
    generate_paper_chaotic_sequence,
    generate_permutation_parameters,
    generate_xnq,
)


@pytest.fixture
def secret_key() -> SecretKey:
    """Provide a valid paper-format key for parameter tests."""
    return SecretKey(key_x0=0.314, K1=123_456, K2=234_567, K3=345_678, N0=1000)


def test_paper_experimental_keys_are_accepted() -> None:
    """The experimental key values reported by the paper must be accepted."""
    key = SecretKey(
        key_x0=0.3,
        K1=65_536,
        K2=65_535,
        K3=65_534,
        N0=1000,
    )

    assert key.key_x0 == 0.3
    assert key.K1 == 65_536
    assert key.K2 == 65_535
    assert key.K3 == 65_534
    assert key.N0 == 1000
    assert key.key_range_profile == "reproduction"


def test_declared_paper_key_range_is_explicit_and_enforced() -> None:
    assert SecretKey(0.3, 100_000, 10**12, 999_999, 1000, "declared_paper").K1 == 100_000
    for field in ("K1", "K2", "K3"):
        values = {"K1": 100_000, "K2": 100_000, "K3": 100_000}
        values[field] = 65_536
        with pytest.raises(ValueError, match=field):
            SecretKey(0.3, N0=1000, key_range_profile="declared_paper", **values)  # type: ignore[arg-type]


def test_reproduction_profile_preserves_paper_example_but_caps_upper_bound() -> None:
    SecretKey(0.3, 65_536, 65_535, 65_534, 1000)
    with pytest.raises(ValueError, match=r"10\^12"):
        SecretKey(0.3, 10**12 + 1, 100_000, 100_000, 1000)


def test_valid_secret_key_creation(secret_key: SecretKey) -> None:
    """All values at valid paper ranges construct a key."""
    assert secret_key.K1 == 123_456
    assert SecretKey(0.5, 10**5, 10**12, 999_999, 2500).N0 == 2500


@pytest.mark.parametrize("x0", [-1.0, 1.0, -1.1, 1.1, np.nan, np.inf])
def test_invalid_key_x0(x0: float) -> None:
    with pytest.raises(ValueError, match="key_x0"):
        SecretKey(x0, 100_000, 100_000, 100_000, 1000)


# @pytest.mark.parametrize("field", ["K1", "K2", "K3"])
# @pytest.mark.parametrize("value", [99_999, 10**12 + 1, 1.5])
# def test_invalid_k_ranges(field: str, value: object) -> None:
#     values = {"K1": 100_000, "K2": 100_000, "K3": 100_000}
#     values[field] = value
#     with pytest.raises(ValueError, match=field):
#         SecretKey(0.2, N0=1000, **values)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["K1", "K2", "K3"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_k_values(field: str, value: object) -> None:
    values = {"K1": 100_000, "K2": 100_000, "K3": 100_000}
    values[field] = value

    with pytest.raises(ValueError, match=field):
        SecretKey(0.2, N0=1000, **values)  # type: ignore[arg-type]


@pytest.mark.parametrize("n0", [999, 2501, 1000.5])
def test_invalid_n0_range(n0: object) -> None:
    with pytest.raises(ValueError, match="N0"):
        SecretKey(0.2, 100_000, 100_000, 100_000, n0)  # type: ignore[arg-type]


def test_paper_sequence_length_and_indexing(secret_key: SecretKey) -> None:
    """Python xn[0] is the first value after the N0 discarded states."""
    xn = generate_paper_chaotic_sequence(secret_key, height=2, width=3)
    expected = generate_chebyshev_sequence(secret_key.key_x0, 1, secret_key.N0, a=4)

    assert len(xn) == 2 * 3 + 9
    assert xn[0] == expected[0]


def test_xnq_matches_manual_equation(secret_key: SecretKey) -> None:
    """xnq uses floor before Python integer XOR, exactly as specified."""
    xn = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9])
    key_xor = secret_key.K1 ^ secret_key.K2 ^ secret_key.K3
    expected = [key_xor ^ floor(float(value) * 10**15) for value in xn]

    assert generate_xnq(xn, secret_key) == expected


def test_compute_rgb_sums() -> None:
    """Channel totals are computed independently without overflow."""
    r = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    g = np.array([[5, 6], [7, 8]], dtype=np.uint8)
    b = np.array([[9, 10], [11, 12]], dtype=np.uint8)

    assert compute_rgb_sums(r, g, b) == (10, 26, 42)


def test_normal_permutation_parameters_match_manual_equations(secret_key: SecretKey) -> None:
    """Normal-case parameter equations use XOR before addition and modulo."""
    r = np.array([[1, 2]], dtype=np.uint8)
    g = np.array([[3, 4]], dtype=np.uint8)
    b = np.array([[5, 6]], dtype=np.uint8)
    xnq = [11, 22, 33, 44, 55, 66, 77, 88, 99]
    sumr, sumg, sumb = 3, 7, 11
    key_xor = secret_key.K1 ^ secret_key.K2 ^ secret_key.K3
    br = ((xnq[0] ^ sumr) + (xnq[1] ^ sumg) + (xnq[2] ^ sumb)) % 256
    bg = ((xnq[3] ^ sumr) + (xnq[4] ^ sumg) + (xnq[5] ^ sumb)) % 256
    bb = ((xnq[6] ^ sumr) + (xnq[7] ^ sumg) + (xnq[8] ^ sumb)) % 256
    expected = PermutationParameters(
        br, ((br + 1) * key_xor) % 65536 + 1,
        bg, ((bg + 1) * key_xor) % 65536 + 1,
        bb, ((bb + 1) * key_xor) % 65536 + 1,
    )

    assert generate_permutation_parameters(r, g, b, xnq, secret_key) == expected


def test_zero_image_uses_special_parameter_equations(secret_key: SecretKey) -> None:
    """All-zero RGB channels use the paper's special XOR-only equations."""
    image = np.zeros((2, 2), dtype=np.uint8)
    xnq = [11, 22, 33, 44, 55, 66, 77, 88, 99]
    key_xor = secret_key.K1 ^ secret_key.K2 ^ secret_key.K3
    br = (xnq[0] ^ xnq[1] ^ xnq[2]) % 256
    bg = (xnq[3] ^ xnq[4] ^ xnq[5]) % 256
    bb = (xnq[6] ^ xnq[7] ^ xnq[8]) % 256

    result = generate_permutation_parameters(image, image, image, xnq, secret_key)

    assert result == PermutationParameters(
        br, ((br + 1) * key_xor) % 65536 + 1,
        bg, ((bg + 1) * key_xor) % 65536 + 1,
        bb, ((bb + 1) * key_xor) % 65536 + 1,
    )


def test_parameter_output_ranges(secret_key: SecretKey) -> None:
    """Each derived parameter remains within the paper's stated modulo ranges."""
    channel = np.array([[250, 255]], dtype=np.uint8)
    result = generate_permutation_parameters(channel, channel, channel, list(range(9)), secret_key)

    assert all(0 <= value <= 255 for value in (result.br, result.bg, result.bb))
    assert all(1 <= value <= 65536 for value in (result.ar, result.ag, result.ab))


@pytest.mark.parametrize(
    "r, g, b",
    [
        (np.zeros((2, 2)), np.zeros((2, 3)), np.zeros((2, 2))),
        (np.zeros((2, 2, 1)), np.zeros((2, 2, 1)), np.zeros((2, 2, 1))),
    ],
)
def test_invalid_image_shapes_are_rejected(
    r: np.ndarray, g: np.ndarray, b: np.ndarray, secret_key: SecretKey
) -> None:
    with pytest.raises(ValueError):
        generate_permutation_parameters(r, g, b, list(range(9)), secret_key)


@pytest.mark.parametrize("xnq", [list(range(8)), list(range(10)), [0] * 8 + [1.5]])
def test_invalid_xnq_is_rejected(xnq: list[object], secret_key: SecretKey) -> None:
    image = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        generate_permutation_parameters(image, image, image, xnq, secret_key)  # type: ignore[arg-type]
