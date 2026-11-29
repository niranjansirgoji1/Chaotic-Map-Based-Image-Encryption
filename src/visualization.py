"""Reusable report-oriented visualizations for RGB image experiments."""

from pathlib import Path
from typing import Union

import matplotlib
import numpy as np

from image_utils import split_rgb
from metrics import calculate_histogram


matplotlib.use("Agg")
import matplotlib.pyplot as plt


PathLike = Union[str, Path]
CHANNELS = (("Red", "red"), ("Green", "green"), ("Blue", "blue"))


def save_rgb_histogram(image: np.ndarray, path: PathLike, title: str) -> Path:
    """Save a 256-bin, unnormalized RGB-channel histogram figure for *image*."""
    r, g, b = split_rgb(image)
    channels = (r, g, b)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 6))
    intensities = np.arange(256)
    for (label, color), channel in zip(CHANNELS, channels):
        axis.plot(intensities, calculate_histogram(channel), color=color, label=label, linewidth=1.2)

    axis.set_title(title)
    axis.set_xlabel("Intensity value")
    axis.set_ylabel("Frequency (count)")
    axis.set_xlim(0, 255)
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    return output_path
