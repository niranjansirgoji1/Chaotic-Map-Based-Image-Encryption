"""Profile permutation and record intermediate/ciphertext reference hashes."""

import argparse
import cProfile
import hashlib
import io
import json
from pathlib import Path
import pstats
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from diffusion import diffuse_rgb_channels
from encryption import encrypt_image
from image_utils import combine_rgb, load_rgb_image, split_rgb
from key_generation import (
    SecretKey,
    generate_paper_chaotic_sequence,
    generate_permutation_parameters,
    generate_xnq,
)
from permutation import permute_rgb_channels


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    image = load_rgb_image(args.image)
    key = SecretKey(0.3, 65_536, 65_535, 65_534, 1000)
    height, width, _ = image.shape
    r, g, b = split_rgb(image)
    xn = generate_paper_chaotic_sequence(key, height, width)
    parameters = generate_permutation_parameters(r, g, b, generate_xnq(xn, key), key)

    profiler = cProfile.Profile()
    permuted = profiler.runcall(permute_rgb_channels, r, g, b, parameters)
    cipher = combine_rgb(*diffuse_rgb_channels(*permuted, xn, key, parameters))
    reference_cipher = encrypt_image(image, key)
    if not np.array_equal(cipher, reference_cipher):
        raise AssertionError("profiled pipeline differs from encrypt_image output")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    stats = pstats.Stats(profiler).strip_dirs().sort_stats("cumulative")
    stream = io.StringIO()
    stats.stream = stream
    stats.print_stats(30)
    (args.output_dir / "permutation_profile.txt").write_text(stream.getvalue(), encoding="utf-8")
    metadata = {
        "experiment": "permutation_profile_and_equivalence_reference",
        "source_image": str(args.image.resolve()),
        "source_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
        "shape_height_width_channels": list(image.shape),
        "key": {"key_x0": 0.3, "K1": 65536, "K2": 65535, "K3": 65534, "N0": 1000},
        "parameters": vars(parameters),
        "permuted_channel_sha256": {
            name: _sha256(channel) for name, channel in zip(("R", "G", "B"), permuted)
        },
        "ciphertext_sha256": _sha256(cipher),
        "manual_pipeline_matches_encrypt_image": True,
        "profile_scope": "permute_rgb_channels only; includes sequential swaps and map target calculation",
    }
    (args.output_dir / "equivalence.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Profile: {args.output_dir / 'permutation_profile.txt'}")
    print(f"Reference hashes: {args.output_dir / 'equivalence.json'}")
    print("Ciphertext SHA-256:", metadata["ciphertext_sha256"])
    print(stream.getvalue())


if __name__ == "__main__":
    main()
