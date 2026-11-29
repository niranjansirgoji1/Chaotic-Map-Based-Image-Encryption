"""Small utilities for loading, saving, and handling RGB images."""

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, UnidentifiedImageError


PathLike = Union[str, Path]


def load_rgb_image(path: PathLike) -> np.ndarray:
    """Load an image as an ``(height, width, 3)`` RGB ``uint8`` array.

    Images with other modes, such as grayscale or RGBA, are explicitly
    converted to RGB before being returned.
    """
    try:
        with Image.open(path) as source:
            image = source.convert("RGB")
            return np.asarray(image, dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Could not load image from {path!s}") from exc


def save_rgb_image(image: np.ndarray, path: PathLike) -> None:
    """Save an RGB ``uint8`` array to *path* without reordering channels.

    Parent directories are created when they do not already exist.
    """
    _validate_rgb_image(image, name="image")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(output_path)


def split_rgb(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return copies of the red, green, and blue channels of an RGB image."""
    _validate_rgb_image_shape(image, name="image")
    return image[:, :, 0].copy(), image[:, :, 1].copy(), image[:, :, 2].copy()


def combine_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Combine equally sized 2D R, G, and B channels into a ``uint8`` image."""
    for name, channel in (("r", r), ("g", g), ("b", b)):
        if not isinstance(channel, np.ndarray) or channel.ndim != 2:
            raise ValueError(f"{name} must be a 2D NumPy array")

    if r.shape != g.shape or r.shape != b.shape:
        raise ValueError("r, g, and b must have the same shape")

    return np.stack((r, g, b), axis=-1).astype(np.uint8, copy=False)


def _validate_rgb_image(image: np.ndarray, *, name: str) -> None:
    """Validate an RGB ``uint8`` image array."""
    _validate_rgb_image_shape(image, name=name)
    if image.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8; got {image.dtype}")


def _validate_rgb_image_shape(image: np.ndarray, *, name: str) -> None:
    """Validate that an array has the shape of an RGB image."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        shape = getattr(image, "shape", None)
        raise ValueError(f"{name} must have shape (height, width, 3); got {shape}")
