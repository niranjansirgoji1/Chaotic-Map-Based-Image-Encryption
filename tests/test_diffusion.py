import sys
from math import floor
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion import (
    compute_num,
    diffuse_channel,
    diffuse_rgb_channels,
    generate_diffusion_matrix,
    inverse_diffuse_channel,
    inverse_diffuse_rgb_channels,
)
from key_generation import PermutationParameters, SecretKey


@pytest.fixture
def secret_key() -> SecretKey:
    return SecretKey(0.25, 123_456, 234_567, 345_678, 1000)


@pytest.fixture
def parameters() -> PermutationParameters:
    return PermutationParameters(br=5, ar=12, bg=9, ag=17, bb=13, ab=23)


def _xn(pixel_count: int) -> np.ndarray:
    """Create a sequence with nine reserved entries and inspectable values after it."""
    return np.array([0.0] * 9 + [0.125, -0.25, 0.5, -0.75, 0.9, -0.1][:pixel_count])


def test_diffusion_matrix_has_pixel_count_values_and_byte_range(secret_key: SecretKey) -> None:
    matrix = generate_diffusion_matrix(_xn(6), 2, 3, secret_key)

    assert matrix.shape == (6,)
    assert matrix.dtype == np.uint8
    assert np.all(matrix >= 0)
    assert np.all(matrix <= 255)


def test_diffusion_matrix_matches_manual_formula(secret_key: SecretKey) -> None:
    xn = np.array([99.0] * 9 + [0.125, -0.25, 0.5, -0.75])
    key_xor = secret_key.K1 ^ secret_key.K2 ^ secret_key.K3
    expected = [floor(float(value) * key_xor) % 256 for value in xn[9:]]

    assert np.array_equal(generate_diffusion_matrix(xn, 2, 2, secret_key), np.array(expected, dtype=np.uint8))


def test_compute_num_matches_manual_equation(
    secret_key: SecretKey, parameters: PermutationParameters
) -> None:
    expected = (
        parameters.ar * parameters.br + parameters.ag * parameters.bg + parameters.ab * parameters.bb
    ) ^ (secret_key.K1 + secret_key.K2 + secret_key.K3)

    assert compute_num(parameters, secret_key) == expected


def test_first_rgb_cipher_values_follow_paper_initialization(
    secret_key: SecretKey, parameters: PermutationParameters
) -> None:
    channels = tuple(np.array([[10, 20]], dtype=np.uint8) for _ in range(3))
    cipher_r, cipher_g, cipher_b = diffuse_rgb_channels(*channels, _xn(2), secret_key, parameters)

    assert cipher_r.ravel()[0] == (parameters.br + secret_key.K1) % 256
    assert cipher_g.ravel()[0] == (parameters.bg + secret_key.K2) % 256
    assert cipher_b.ravel()[0] == (parameters.bb + secret_key.K3) % 256


def test_channel_diffusion_matches_manual_chained_example() -> None:
    channel = np.array([[10, 20, 30]], dtype=np.uint8)
    matrix = np.array([7, 8, 9], dtype=np.uint8)
    initial_cipher = 42
    num = 99
    expected = [initial_cipher]
    for value, diffusion in zip(channel.ravel()[1:], matrix[1:]):
        expected.append((((int(value) ^ int(diffusion)) + num) % 256) ^ expected[-1])

    assert np.array_equal(
        diffuse_channel(channel, matrix, initial_cipher, num), np.array([expected], dtype=np.uint8)
    )


def test_forward_diffusion_preserves_input_and_shape() -> None:
    channel = np.arange(6, dtype=np.uint8).reshape(2, 3)
    original = channel.copy()
    result = diffuse_channel(channel, np.arange(6, dtype=np.uint8), 10, 20)

    assert np.array_equal(channel, original)
    assert result.shape == channel.shape


def test_inverse_diffusion_recovers_indices_after_zero() -> None:
    channel = np.array([[99, 10, 20], [30, 40, 50]], dtype=np.uint8)
    matrix = np.array([3, 4, 5, 6, 7, 8], dtype=np.uint8)
    cipher = diffuse_channel(channel, matrix, initial_cipher=42, num=123)
    recovered = inverse_diffuse_channel(cipher, matrix, num=123)

    assert recovered.ravel()[0] == 0
    assert np.array_equal(recovered.ravel()[1:], channel.ravel()[1:])


def test_original_initialization_does_not_encode_first_plain_byte() -> None:
    """Changing P[0] leaves C[0] fixed; inversion must expose the loss."""
    matrix = np.array([3, 4, 5], dtype=np.uint8)
    first = np.array([[10, 20, 30]], dtype=np.uint8)
    changed = np.array([[99, 20, 30]], dtype=np.uint8)

    first_cipher = diffuse_channel(first, matrix, initial_cipher=42, num=123)
    changed_cipher = diffuse_channel(changed, matrix, initial_cipher=42, num=123)
    recovered = inverse_diffuse_channel(first_cipher, matrix, num=123)

    assert first_cipher[0, 0] == changed_cipher[0, 0] == 42
    assert np.array_equal(first_cipher, changed_cipher)
    assert recovered[0, 0] == 0
    assert np.array_equal(recovered.ravel()[1:], first.ravel()[1:])


def test_inverse_diffusion_non_square_channel() -> None:
    channel = np.arange(15, dtype=np.uint8).reshape(3, 5)
    matrix = np.arange(15, dtype=np.uint8)
    recovered = inverse_diffuse_channel(diffuse_channel(channel, matrix, 11, 77), matrix, 77)

    assert np.array_equal(recovered.ravel()[1:], channel.ravel()[1:])


def test_rgb_diffusion_is_independent_per_channel(
    secret_key: SecretKey, parameters: PermutationParameters
) -> None:
    r = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    g = np.array([[5, 6], [7, 8]], dtype=np.uint8)
    b = np.array([[9, 10], [11, 12]], dtype=np.uint8)
    xn = _xn(4)
    matrix = generate_diffusion_matrix(xn, 2, 2, secret_key)
    num = compute_num(parameters, secret_key)
    result = diffuse_rgb_channels(r, g, b, xn, secret_key, parameters)
    expected = (
        diffuse_channel(r, matrix, (parameters.br + secret_key.K1) % 256, num),
        diffuse_channel(g, matrix, (parameters.bg + secret_key.K2) % 256, num),
        diffuse_channel(b, matrix, (parameters.bb + secret_key.K3) % 256, num),
    )

    assert all(np.array_equal(actual, wanted) for actual, wanted in zip(result, expected))


def test_rgb_inverse_recovers_indices_after_zero(
    secret_key: SecretKey, parameters: PermutationParameters
) -> None:
    channels = (
        np.arange(6, dtype=np.uint8).reshape(2, 3) + 10,
        np.arange(6, dtype=np.uint8).reshape(2, 3) + 30,
        np.arange(6, dtype=np.uint8).reshape(2, 3) + 50,
    )
    cipher = diffuse_rgb_channels(*channels, _xn(6), secret_key, parameters)
    recovered = inverse_diffuse_rgb_channels(*cipher, _xn(6), secret_key, parameters)

    for original, restored in zip(channels, recovered):
        assert restored.ravel()[0] == 0
        assert np.array_equal(restored.ravel()[1:], original.ravel()[1:])


@pytest.mark.parametrize("channel", [np.zeros(3), np.zeros((1, 1, 1))])
def test_invalid_channel_shapes_are_rejected(channel: np.ndarray) -> None:
    with pytest.raises(ValueError):
        diffuse_channel(channel, np.array([1], dtype=np.uint8), 1, 1)


def test_rgb_different_shapes_are_rejected(secret_key: SecretKey, parameters: PermutationParameters) -> None:
    with pytest.raises(ValueError):
        diffuse_rgb_channels(
            np.zeros((2, 2)), np.zeros((2, 3)), np.zeros((2, 2)), _xn(4), secret_key, parameters
        )


def test_invalid_secret_key_is_rejected(parameters: PermutationParameters) -> None:
    with pytest.raises(ValueError):
        generate_diffusion_matrix(_xn(1), 1, 1, object())  # type: ignore[arg-type]


def test_invalid_parameters_are_rejected(secret_key: SecretKey) -> None:
    with pytest.raises(ValueError):
        diffuse_rgb_channels(
            np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), _xn(1), secret_key, object()  # type: ignore[arg-type]
        )


def test_too_short_chaotic_sequence_is_rejected(secret_key: SecretKey) -> None:
    with pytest.raises(ValueError):
        generate_diffusion_matrix(np.zeros(12), 2, 2, secret_key)
