"""Original-2018-paper chained diffusion operations.

The paper initializes each channel with ``C[0] = (b + K) mod 256``. This
initial value does not depend on ``P[0]``. Consequently, that first permuted
plaintext byte is not encoded by the diffusion stage. Inverse diffusion uses
zero as an explicit placeholder at index zero; after inverse permutation,
one source value per channel is therefore unknown (and differs if it was not
already zero). This is an information loss in the original equation, not a
rounding error or an inverse-arithmetic defect.
"""

from math import floor
from numbers import Integral, Real
from typing import Sequence

import numpy as np

from key_generation import PermutationParameters, SecretKey


def generate_diffusion_matrix(
    xn: Sequence[float] | np.ndarray,
    height: int,
    width: int,
    secret_key: SecretKey,
) -> np.ndarray:
    """Build the paper's ``height * width`` byte diffusion matrix from ``xn[9:]``."""
    _validate_secret_key(secret_key)
    _validate_positive_integer(height, name="height")
    _validate_positive_integer(width, name="width")
    pixel_count = height * width
    if len(xn) < 9 + pixel_count:
        raise ValueError("xn must contain nine reserved values plus diffusion values")

    key_xor = int(secret_key.K1) ^ int(secret_key.K2) ^ int(secret_key.K3)
    matrix = np.empty(pixel_count, dtype=np.uint8)
    for index, value in enumerate(xn[9 : 9 + pixel_count]):
        if not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("xn values used for diffusion must be finite real numbers")
        matrix[index] = floor(float(value) * key_xor) % 256
    return matrix


def compute_num(parameters: PermutationParameters, secret_key: SecretKey) -> int:
    """Compute the original paper's diffusion ``num`` value."""
    _validate_parameters(parameters)
    _validate_secret_key(secret_key)
    parameter_sum = (
        int(parameters.ar) * int(parameters.br)
        + int(parameters.ag) * int(parameters.bg)
        + int(parameters.ab) * int(parameters.bb)
    )
    key_sum = int(secret_key.K1) + int(secret_key.K2) + int(secret_key.K3)
    return parameter_sum ^ key_sum


def diffuse_channel(channel: np.ndarray, diffusion_matrix: np.ndarray, initial_cipher: int, num: int) -> np.ndarray:
    """Diffuse one channel using the original paper's forward chained equation.

    The first output byte is ``initial_cipher`` and intentionally does not
    depend on ``channel.ravel()[0]``; this preserves the paper's equation.
    """
    _validate_channel(channel)
    _validate_diffusion_inputs(channel, diffusion_matrix, initial_cipher, num)

    plain = channel.ravel(order="C")
    cipher = np.empty(plain.size, dtype=np.uint8)
    cipher[0] = int(initial_cipher)
    for index in range(1, plain.size):
        mixed = ((int(plain[index]) ^ int(diffusion_matrix[index])) + int(num)) % 256
        cipher[index] = mixed ^ int(cipher[index - 1])
    return cipher.reshape(channel.shape, order="C")


def inverse_diffuse_channel(
    channel: np.ndarray, diffusion_matrix: np.ndarray, num: int
) -> np.ndarray:
    """Invert chained diffusion for flattened indices one onward.

    The returned flattened index zero is always ``0`` as an explicit
    unrecoverable placeholder.  Under the original paper equation, the first
    cipher pixel contains no information about the first permuted plaintext
    pixel, so it cannot be recovered from these inputs.
    """
    _validate_channel(channel)
    _validate_diffusion_inputs(channel, diffusion_matrix, initial_cipher=0, num=num)

    cipher = channel.ravel(order="C")
    recovered = np.zeros(cipher.size, dtype=np.uint8)
    for index in range(1, cipher.size):
        recovered[index] = (
            (((int(cipher[index]) ^ int(cipher[index - 1])) - int(num)) % 256)
            ^ int(diffusion_matrix[index])
        )
    return recovered.reshape(channel.shape, order="C")


def diffuse_rgb_channels(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    xn: Sequence[float] | np.ndarray,
    secret_key: SecretKey,
    parameters: PermutationParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diffuse three permuted RGB channels with shared chaotic diffusion bytes."""
    _validate_rgb_inputs(r, g, b, secret_key, parameters)
    diffusion_matrix = generate_diffusion_matrix(xn, r.shape[0], r.shape[1], secret_key)
    num = compute_num(parameters, secret_key)
    return (
        diffuse_channel(r, diffusion_matrix, (int(parameters.br) + int(secret_key.K1)) % 256, num),
        diffuse_channel(g, diffusion_matrix, (int(parameters.bg) + int(secret_key.K2)) % 256, num),
        diffuse_channel(b, diffusion_matrix, (int(parameters.bb) + int(secret_key.K3)) % 256, num),
    )


def inverse_diffuse_rgb_channels(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    xn: Sequence[float] | np.ndarray,
    secret_key: SecretKey,
    parameters: PermutationParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse-diffuse RGB channels, with zero placeholders at each index zero."""
    _validate_rgb_inputs(r, g, b, secret_key, parameters)
    diffusion_matrix = generate_diffusion_matrix(xn, r.shape[0], r.shape[1], secret_key)
    num = compute_num(parameters, secret_key)
    return (
        inverse_diffuse_channel(r, diffusion_matrix, num),
        inverse_diffuse_channel(g, diffusion_matrix, num),
        inverse_diffuse_channel(b, diffusion_matrix, num),
    )


def _validate_positive_integer(value: int, *, name: str) -> None:
    """Validate a positive, non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_secret_key(secret_key: SecretKey) -> None:
    """Validate the secret-key container."""
    if not isinstance(secret_key, SecretKey):
        raise ValueError("secret_key must be a SecretKey instance")


def _validate_parameters(parameters: PermutationParameters) -> None:
    """Validate the parameter container and its integer values."""
    if not isinstance(parameters, PermutationParameters):
        raise ValueError("parameters must be a PermutationParameters instance")
    for name, value in vars(parameters).items():
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"parameters.{name} must be an integer")


def _validate_channel(channel: np.ndarray) -> None:
    """Validate a non-empty two-dimensional NumPy channel."""
    if not isinstance(channel, np.ndarray) or channel.ndim != 2 or channel.size == 0:
        raise ValueError("channel must be a non-empty 2D NumPy array")


def _validate_diffusion_inputs(
    channel: np.ndarray, diffusion_matrix: np.ndarray, initial_cipher: int, num: int
) -> None:
    """Validate a channel's matrix and scalar diffusion inputs."""
    if not isinstance(diffusion_matrix, np.ndarray) or diffusion_matrix.ndim != 1:
        raise ValueError("diffusion_matrix must be a one-dimensional NumPy array")
    if diffusion_matrix.size != channel.size:
        raise ValueError("diffusion_matrix length must equal the channel pixel count")
    _validate_integer(initial_cipher, name="initial_cipher")
    _validate_integer(num, name="num")


def _validate_integer(value: int, *, name: str) -> None:
    """Validate an integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")


def _validate_rgb_inputs(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    secret_key: SecretKey,
    parameters: PermutationParameters,
) -> None:
    """Validate compatible non-empty RGB channels plus shared inputs."""
    _validate_channel(r)
    _validate_channel(g)
    _validate_channel(b)
    if r.shape != g.shape or r.shape != b.shape:
        raise ValueError("r, g, and b must have identical shapes")
    _validate_secret_key(secret_key)
    _validate_parameters(parameters)
