"""Encryption orchestration for the original 2018 image-encryption paper."""

import numpy as np

from diffusion import diffuse_rgb_channels
from image_utils import combine_rgb, split_rgb
from key_generation import (
    SecretKey,
    generate_paper_chaotic_sequence,
    generate_permutation_parameters,
    generate_xnq,
)
from permutation import permute_rgb_channels


def encrypt_image(image: np.ndarray, secret_key: SecretKey) -> np.ndarray:
    """Encrypt an RGB ``uint8`` image using the original paper's pipeline."""
    _validate_rgb_image(image, name="image")
    _validate_secret_key(secret_key)

    height, width, _ = image.shape
    r, g, b = split_rgb(image)
    xn = generate_paper_chaotic_sequence(secret_key, height, width)
    xnq = generate_xnq(xn, secret_key)
    parameters = generate_permutation_parameters(r, g, b, xnq, secret_key)
    permuted_r, permuted_g, permuted_b = permute_rgb_channels(r, g, b, parameters)
    cipher_r, cipher_g, cipher_b = diffuse_rgb_channels(
        permuted_r, permuted_g, permuted_b, xn, secret_key, parameters
    )
    return combine_rgb(cipher_r, cipher_g, cipher_b)


def _validate_rgb_image(image: np.ndarray, *, name: str) -> None:
    """Validate the image format accepted by the encryption pipeline."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} must have shape (height, width, 3)")
    if image.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"{name} must have positive height and width")


def _validate_secret_key(secret_key: SecretKey) -> None:
    """Validate the secret-key container."""
    if not isinstance(secret_key, SecretKey):
        raise ValueError("secret_key must be a SecretKey instance")
