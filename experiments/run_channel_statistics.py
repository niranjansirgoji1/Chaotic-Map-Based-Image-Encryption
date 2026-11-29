"""Write per-channel histogram variance and four-direction correlation data."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from encryption import encrypt_image
from image_utils import load_rgb_image, split_rgb
from key_generation import SecretKey
from metrics import (
    calculate_adjacent_pixel_correlation,
    calculate_entropy,
    calculate_histogram_variance,
)


CHANNEL_NAMES = ("R", "G", "B")
DIRECTIONS = ("horizontal", "vertical", "diagonal", "anti_diagonal")


def _default_output_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return PROJECT_ROOT / "results" / "experiment_runs" / f"channel_statistics_{stamp}"


def _image_statistics(image: np.ndarray) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for name, channel in zip(CHANNEL_NAMES, split_rgb(image)):
        result[name] = {
            "entropy_bits": calculate_entropy(channel),
            "histogram_variance_population_256_bins": calculate_histogram_variance(channel),
            "correlation": {
                direction: calculate_adjacent_pixel_correlation(channel, direction)
                for direction in DIRECTIONS
            },
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=PROJECT_ROOT / "data" / "input" / "lena.png")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    original = load_rgb_image(args.image)
    key = SecretKey(0.3, 65_536, 65_535, 65_534, 1000)
    encrypted = encrypt_image(original, key)
    output_dir = args.output_dir or _default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "experiment": "per_channel_image_statistics_original_2018_algorithm",
        "source_image": str(args.image.resolve()),
        "source_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
        "image_shape_height_width_channels": list(original.shape),
        "key": {"key_x0": 0.3, "K1": 65536, "K2": 65535, "K3": 65534, "N0": 1000},
        "key_range_profile": key.key_range_profile,
        "directions": list(DIRECTIONS),
        "original": _image_statistics(original),
        "encrypted": _image_statistics(encrypted),
        "limitations": [
            "Statistical measurements are not a cryptographic security evaluation.",
            "Paper comparison requires matching image content, size, channel, and metric protocol.",
        ],
    }
    (output_dir / "statistics.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Image: {args.image} ({original.shape[1]} x {original.shape[0]} RGB)")
    print(f"Results: {output_dir / 'statistics.json'}")
    for state in ("original", "encrypted"):
        print(f"{state.title()} image")
        for channel in CHANNEL_NAMES:
            values = metadata[state][channel]
            corr = values["correlation"]
            print(
                f"  {channel}: entropy={values['entropy_bits']:.8f}, "
                f"hist_var={values['histogram_variance_population_256_bins']:.8f}, "
                + ", ".join(f"{name}={corr[name]:.8f}" for name in DIRECTIONS)
            )


if __name__ == "__main__":
    main()
