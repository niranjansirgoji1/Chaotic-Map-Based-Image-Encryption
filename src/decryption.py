"""Decryption orchestration for the original 2018 image-encryption paper."""

from numbers import Integral

import numpy as np

from diffusion import inverse_diffuse_rgb_channels
from image_utils import combine_rgb, split_rgb
from key_generation import PermutationParameters, SecretKey, generate_paper_chaotic_sequence
from permutation import inverse_permute_rgb_channels


def recover_permutation_parameters(
    cipher_r: np.ndarray,
    cipher_g: np.ndarray,
    cipher_b: np.ndarray,
    secret_key: SecretKey,
) -> PermutationParameters:
    """Recover paper permutation parameters from the first cipher pixels."""
    _validate_cipher_channels(cipher_r, cipher_g, cipher_b)
    _validate_secret_key(secret_key)

    br = (int(cipher_r.ravel(order="C")[0]) + 256 - int(secret_key.K1)) % 256
    bg = (int(cipher_g.ravel(order="C")[0]) + 256 - int(secret_key.K2)) % 256
    bb = (int(cipher_b.ravel(order="C")[0]) + 256 - int(secret_key.K3)) % 256
    key_xor = int(secret_key.K1) ^ int(secret_key.K2) ^ int(secret_key.K3)
    ar = ((br + 1) * key_xor) % 65536 + 1
    ag = ((bg + 1) * key_xor) % 65536 + 1
    ab = ((bb + 1) * key_xor) % 65536 + 1
    return PermutationParameters(br=br, ar=ar, bg=bg, ag=ag, bb=bb, ab=ab)


def decrypt_image(encrypted_image: np.ndarray, secret_key: SecretKey) -> np.ndarray:
    """Decrypt an image as far as the original paper's equations permit.

    The paper's first diffusion values omit the first permuted plaintext pixel.
    Thus one source pixel per channel becomes zero after inverse diffusion and
    inverse permutation; this function intentionally does not guess it.
    """
    _validate_rgb_image(encrypted_image, name="encrypted_image")
    _validate_secret_key(secret_key)

    height, width, _ = encrypted_image.shape
    cipher_r, cipher_g, cipher_b = split_rgb(encrypted_image)
    xn = generate_paper_chaotic_sequence(secret_key, height, width)
    parameters = recover_permutation_parameters(cipher_r, cipher_g, cipher_b, secret_key)
    permuted_r, permuted_g, permuted_b = inverse_diffuse_rgb_channels(
        cipher_r, cipher_g, cipher_b, xn, secret_key, parameters
    )
    r, g, b = inverse_permute_rgb_channels(permuted_r, permuted_g, permuted_b, parameters)
    return combine_rgb(r, g, b)


def _validate_cipher_channels(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> None:
    """Validate compatible non-empty cipher channel arrays."""
    for name, channel in (("cipher_r", r), ("cipher_g", g), ("cipher_b", b)):
        if not isinstance(channel, np.ndarray) or channel.ndim != 2 or channel.size == 0:
            raise ValueError(f"{name} must be a non-empty 2D NumPy array")
    if r.shape != g.shape or r.shape != b.shape:
        raise ValueError("cipher channels must have identical shapes")


def _validate_rgb_image(image: np.ndarray, *, name: str) -> None:
    """Validate an RGB ``uint8`` image."""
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
