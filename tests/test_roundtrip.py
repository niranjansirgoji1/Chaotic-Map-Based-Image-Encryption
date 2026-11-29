import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from decryption import decrypt_image, recover_permutation_parameters
from encryption import encrypt_image
from image_utils import split_rgb
from key_generation import (
    PermutationParameters,
    SecretKey,
    generate_paper_chaotic_sequence,
    generate_permutation_parameters,
    generate_xnq,
)
from permutation import permute_channel


@pytest.fixture
def secret_key() -> SecretKey:
    return SecretKey(0.314, 123_456, 234_567, 345_678, 1000)


def _image(height: int = 3, width: int = 5) -> np.ndarray:
    """Return a small RGB image whose channels contain distinct values."""
    values = np.arange(height * width * 3, dtype=np.uint8)
    return values.reshape(height, width, 3)


def _original_parameters(image: np.ndarray, secret_key: SecretKey) -> PermutationParameters:
    """Independently calculate the encryption-stage permutation parameters."""
    height, width, _ = image.shape
    r, g, b = split_rgb(image)
    xn = generate_paper_chaotic_sequence(secret_key, height, width)
    xnq = generate_xnq(xn, secret_key)
    return generate_permutation_parameters(r, g, b, xnq, secret_key)


def test_encryption_output_shape_dtype_and_input_immutability(secret_key: SecretKey) -> None:
    image = _image()
    original = image.copy()
    encrypted = encrypt_image(image, secret_key)

    assert encrypted.shape == image.shape
    assert encrypted.dtype == np.uint8
    assert np.array_equal(image, original)


def test_encryption_is_deterministic(secret_key: SecretKey) -> None:
    image = _image()

    assert np.array_equal(encrypt_image(image, secret_key), encrypt_image(image, secret_key))


def test_parameter_recovery_matches_encryption_parameters(secret_key: SecretKey) -> None:
    image = _image(2, 3)
    expected = _original_parameters(image, secret_key)
    cipher_r, cipher_g, cipher_b = split_rgb(encrypt_image(image, secret_key))

    assert recover_permutation_parameters(cipher_r, cipher_g, cipher_b, secret_key) == expected


def test_faithful_recoverable_pixel_round_trip_on_non_square_image(secret_key: SecretKey) -> None:
    """All but each channel's explicitly unrecoverable source pixel are restored."""
    image = _image(3, 5)
    decrypted = decrypt_image(encrypt_image(image, secret_key), secret_key)
    parameters = _original_parameters(image, secret_key)
    height, width, _ = image.shape
    indices = np.arange(height * width).reshape(height, width)
    original_channels = split_rgb(image)
    decrypted_channels = split_rgb(decrypted)
    pairs = (
        (parameters.ar, parameters.br),
        (parameters.ag, parameters.bg),
        (parameters.ab, parameters.bb),
    )

    for original, recovered, (a, b) in zip(original_channels, decrypted_channels, pairs):
        permuted_indices = permute_channel(indices, a=a, b=b)
        lost_original_index = int(permuted_indices[0, 0])
        mask = np.ones(height * width, dtype=bool)
        mask[lost_original_index] = False

        assert np.array_equal(recovered.ravel()[mask], original.ravel()[mask])
        assert recovered.ravel()[lost_original_index] == 0


def test_non_square_rgb_image_encrypts(secret_key: SecretKey) -> None:
    image = _image(2, 5)
    encrypted = encrypt_image(image, secret_key)

    assert encrypted.shape == (2, 5, 3)
    assert encrypted.dtype == np.uint8


@pytest.mark.parametrize(
    "image",
    [np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 2, 4), dtype=np.uint8), np.zeros((2, 2, 3), dtype=np.int16)],
)
def test_invalid_rgb_images_are_rejected(image: np.ndarray, secret_key: SecretKey) -> None:
    with pytest.raises(ValueError):
        encrypt_image(image, secret_key)
    with pytest.raises(ValueError):
        decrypt_image(image, secret_key)


def test_invalid_secret_key_is_rejected() -> None:
    image = _image(1, 2)
    with pytest.raises(ValueError):
        encrypt_image(image, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        decrypt_image(image, object())  # type: ignore[arg-type]


def test_parameter_recovery_rejects_mismatched_or_empty_cipher_channels(secret_key: SecretKey) -> None:
    with pytest.raises(ValueError):
        recover_permutation_parameters(
            np.zeros((2, 2), dtype=np.uint8),
            np.zeros((2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint8),
            secret_key,
        )
    with pytest.raises(ValueError):
        recover_permutation_parameters(
            np.zeros((0, 2), dtype=np.uint8),
            np.zeros((0, 2), dtype=np.uint8),
            np.zeros((0, 2), dtype=np.uint8),
            secret_key,
        )
