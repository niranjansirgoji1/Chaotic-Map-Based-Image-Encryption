"""Fixed reference vectors for core paper equations.

Expected values below are constants calculated independently from the
equations (Chebyshev T4 polynomial, integer formulas, and hand-worked swaps).
These tests intentionally do not derive expectations through production code.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chaotic_maps import generate_chebyshev_sequence
from diffusion import (
    compute_num,
    diffuse_channel,
    generate_diffusion_matrix,
    inverse_diffuse_channel,
)
from key_generation import (
    PermutationParameters,
    SecretKey,
    generate_permutation_parameters,
    generate_xnq,
)
from permutation import permute_channel


def test_chebyshev_t4_fixed_reference_values() -> None:
    # T4(x) = 8*x**4 - 8*x**2 + 1, iterated from x0=1/4.
    expected = np.array(
        [0.53125, -0.62059783935546875, -0.89446052732959669],
        dtype=np.float64,
    )

    actual = generate_chebyshev_sequence(0.25, length=3, a=4)

    # The production trigonometric identity and polynomial reference round at
    # different points; the bound covers their observed float64 roundoff.
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=5e-16)


def test_key_derived_xnq_fixed_reference_values() -> None:
    key = SecretKey(0.25, 123_456, 234_567, 345_678, 1000)
    xn = [0.125, -0.25, 0.5, -0.75, 0.9, -0.1, 0.33, -0.66, 0.77]
    expected = [
        125000000462921,
        -250000000331703,
        500000000077897,
        -749999999938487,
        899999999946825,
        -100000000184247,
        329999999668297,
        -659999999791031,
        770000000192585,
    ]

    assert generate_xnq(xn, key) == expected


def test_plaintext_related_parameters_fixed_reference_values() -> None:
    key = SecretKey(0.25, 123_456, 234_567, 345_678, 1000)
    red = np.array([[1, 2, 3, 4]], dtype=np.uint8)  # sum 10
    green = np.array([[5, 6, 7, 8]], dtype=np.uint8)  # sum 26
    blue = np.array([[9, 10, 11, 12]], dtype=np.uint8)  # sum 42
    xnq = [1, 2, 3, 10, 20, 30, 100, 200, 300]

    actual = generate_permutation_parameters(red, green, blue, xnq, key)

    assert actual == PermutationParameters(
        br=76,
        ar=34_294,
        bg=66,
        ag=41_756,
        bb=70,
        ab=25_664,
    )


def test_diffusion_stream_and_num_fixed_reference_values() -> None:
    key = SecretKey(0.25, 123_456, 234_567, 345_678, 1000)
    xn = [0.0] * 9 + [0.125, -0.25, 0.5, -0.75]
    parameters = PermutationParameters(5, 12, 9, 17, 13, 23)

    matrix = generate_diffusion_matrix(xn, 2, 2, key)

    np.testing.assert_array_equal(matrix, np.array([9, 237, 36, 201], dtype=np.uint8))
    assert compute_num(parameters, key) == 704_213


def test_sequential_forward_scan_has_fixed_reference_output() -> None:
    source = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint8)

    actual = permute_channel(source, a=2, b=1)

    # Expected result hand-worked by applying the six specified swaps in
    # row-major order, immediately updating the working image after each swap.
    expected = np.array([[1, 2, 0], [4, 5, 3]], dtype=np.uint8)
    np.testing.assert_array_equal(actual, expected)


def test_chained_diffusion_fixed_reference_and_inverse() -> None:
    plain = np.array([[10, 20, 30, 40]], dtype=np.uint8)
    diffusion = np.array([5, 6, 7, 8], dtype=np.uint8)

    cipher = diffuse_channel(plain, diffusion, initial_cipher=17, num=300)
    recovered = inverse_diffuse_channel(cipher, diffusion, num=300)

    # C0=17; subsequent values are [62 XOR 17, 69 XOR 47, 76 XOR 106].
    np.testing.assert_array_equal(cipher, np.array([[17, 47, 106, 38]], dtype=np.uint8))
    np.testing.assert_array_equal(recovered, np.array([[0, 20, 30, 40]], dtype=np.uint8))
