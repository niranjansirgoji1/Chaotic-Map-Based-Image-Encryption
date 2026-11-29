"""Reusable image-encryption evaluation metrics."""

import numpy as np


def calculate_histogram(channel: np.ndarray) -> np.ndarray:
    """Return the 256-bin histogram of a non-empty integer-valued byte array."""
    _validate_byte_valued_array(channel, name="channel")
    values = channel.astype(np.int64, copy=False).ravel()
    return np.bincount(values, minlength=256)


def calculate_entropy(channel: np.ndarray) -> float:
    """Return Shannon information entropy in bits for a byte-valued channel."""
    histogram = calculate_histogram(channel)
    probabilities = histogram[histogram > 0] / histogram.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def calculate_histogram_variance(channel: np.ndarray) -> float:
    """Return the paper-style population variance of a channel's 256 bins."""
    histogram = calculate_histogram(channel).astype(np.float64)
    return float(np.mean((histogram - np.mean(histogram)) ** 2))


def calculate_adjacent_pixel_correlation(channel: np.ndarray, direction: str) -> float:
    """Return Pearson correlation for adjacent pixel pairs in one direction."""
    _validate_real_numeric_array(channel, name="channel")
    if channel.ndim != 2:
        raise ValueError("channel must be a non-empty 2D NumPy array")
    if direction not in {"horizontal", "vertical", "diagonal", "anti_diagonal"}:
        raise ValueError(
            "direction must be 'horizontal', 'vertical', 'diagonal', or 'anti_diagonal'"
        )

    if direction == "horizontal":
        first, second = channel[:, :-1], channel[:, 1:]
    elif direction == "vertical":
        first, second = channel[:-1, :], channel[1:, :]
    elif direction == "diagonal":
        first, second = channel[:-1, :-1], channel[1:, 1:]
    else:
        first, second = channel[:-1, 1:], channel[1:, :-1]

    if first.size == 0:
        raise ValueError(f"channel has no valid {direction} adjacent pairs")

    x = first.astype(np.float64, copy=False).ravel()
    y = second.astype(np.float64, copy=False).ravel()
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    denominator = np.sqrt(np.sum(x_centered**2) * np.sum(y_centered**2))
    if denominator == 0:
        raise ValueError("Pearson correlation is undefined for zero-variance data")
    return float(np.sum(x_centered * y_centered) / denominator)


def calculate_npcr(image1: np.ndarray, image2: np.ndarray) -> float:
    """Return the percentage of unequal corresponding image values (NPCR)."""
    _validate_matching_arrays(image1, image2)
    return float(np.count_nonzero(image1 != image2) / image1.size * 100)


def calculate_uaci(image1: np.ndarray, image2: np.ndarray) -> float:
    """Return the Unified Average Changing Intensity percentage (UACI)."""
    _validate_matching_arrays(image1, image2)
    first, second = _as_float_arrays(image1, image2)
    return float(np.sum(np.abs(first - second)) / (image1.size * 255) * 100)


def calculate_mse(image1: np.ndarray, image2: np.ndarray) -> float:
    """Return mean squared error while avoiding unsigned-integer overflow."""
    _validate_matching_arrays(image1, image2)
    first, second = _as_float_arrays(image1, image2)
    return float(np.mean((first - second) ** 2))


def calculate_psnr(image1: np.ndarray, image2: np.ndarray) -> float:
    """Return 8-bit peak signal-to-noise ratio, or infinity for identical arrays."""
    _validate_matching_arrays(image1, image2)
    _validate_byte_range(image1, name="image1")
    _validate_byte_range(image2, name="image2")
    mse = calculate_mse(image1, image2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10((255**2) / mse))


def _validate_matching_arrays(image1: np.ndarray, image2: np.ndarray) -> None:
    """Validate non-empty NumPy arrays with the same shape."""
    if not isinstance(image1, np.ndarray) or not isinstance(image2, np.ndarray):
        raise ValueError("image1 and image2 must be NumPy arrays")
    if image1.size == 0 or image2.size == 0:
        raise ValueError("image arrays must be non-empty")
    if image1.shape != image2.shape:
        raise ValueError("image arrays must have identical shapes")


def _validate_byte_valued_array(array: np.ndarray, *, name: str) -> None:
    """Validate finite, integer-valued real data in the closed byte range."""
    _validate_real_numeric_array(array, name=name)
    if np.any(array < 0) or np.any(array > 255):
        raise ValueError(f"{name} values must be in the range 0 to 255")
    if np.issubdtype(array.dtype, np.floating) and not np.all(array == np.floor(array)):
        raise ValueError(f"{name} values must be integer-valued")


def _validate_byte_range(array: np.ndarray, *, name: str) -> None:
    """Validate finite real data in the closed byte range."""
    _validate_real_numeric_array(array, name=name)
    if np.any(array < 0) or np.any(array > 255):
        raise ValueError(f"{name} values must be in the range 0 to 255")


def _validate_real_numeric_array(array: np.ndarray, *, name: str) -> None:
    """Validate a non-empty finite real NumPy array and reject Boolean data."""
    if not isinstance(array, np.ndarray):
        raise ValueError(f"{name} must be a NumPy array")
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if np.issubdtype(array.dtype, np.bool_) or not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must contain real numeric values")
    if np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError(f"{name} must contain real numeric values")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")


def _as_float_arrays(image1: np.ndarray, image2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate numeric inputs and expose safe floating-point calculation arrays."""
    _validate_real_numeric_array(image1, name="image1")
    _validate_real_numeric_array(image2, name="image2")
    return image1.astype(np.float64, copy=False), image2.astype(np.float64, copy=False)
