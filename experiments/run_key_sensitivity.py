"""Reproducible one-component key sensitivity experiment.

Encrypts one image with the paper's reported example key, then changes each
component independently: key_x0 by 1e-16 and K1, K2, K3, N0 by +1. Results go
to a unique, non-overwriting run directory.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from encryption import encrypt_image
from image_utils import load_rgb_image, split_rgb
from key_generation import SecretKey
from metrics import calculate_npcr, calculate_uaci


def _default_output_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return PROJECT_ROOT / "results" / "experiment_runs" / f"key_sensitivity_{stamp}"


def _metrics(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    result = {
        "npcr_all_channels_pct": calculate_npcr(first, second),
        "uaci_all_channels_pct": calculate_uaci(first, second),
    }
    for name, a, b in zip(("r", "g", "b"), split_rgb(first), split_rgb(second)):
        result[f"npcr_{name}_pct"] = calculate_npcr(a, b)
        result[f"uaci_{name}_pct"] = calculate_uaci(a, b)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=PROJECT_ROOT / "data" / "input" / "lena.png")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    original = load_rgb_image(args.image)
    baseline_key = SecretKey(0.3, 65_536, 65_535, 65_534, 1000)
    baseline_cipher = encrypt_image(original, baseline_key)
    variants = [
        ("key_x0", SecretKey(0.3 + 1e-16, 65_536, 65_535, 65_534, 1000), 0.3, 0.3 + 1e-16),
        ("K1", SecretKey(0.3, 65_537, 65_535, 65_534, 1000), 65_536, 65_537),
        ("K2", SecretKey(0.3, 65_536, 65_536, 65_534, 1000), 65_535, 65_536),
        ("K3", SecretKey(0.3, 65_536, 65_535, 65_535, 1000), 65_534, 65_535),
        ("N0", SecretKey(0.3, 65_536, 65_535, 65_534, 1001), 1000, 1001),
    ]

    output_dir = args.output_dir or _default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, object]] = []
    for name, key, original_value, modified_value in variants:
        changed_cipher = encrypt_image(original, key)
        rows.append(
            {
                "changed_component": name,
                "original_value": format(original_value, ".17g") if name == "key_x0" else original_value,
                "modified_value": format(modified_value, ".17g") if name == "key_x0" else modified_value,
                **_metrics(baseline_cipher, changed_cipher),
            }
        )

    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "experiment": "key_sensitivity_original_2018_algorithm",
        "source_image": str(args.image.resolve()),
        "source_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
        "image_shape_height_width_channels": list(original.shape),
        "baseline_key": {"key_x0": 0.3, "K1": 65536, "K2": 65535, "K3": 65534, "N0": 1000},
        "key_range_profile": baseline_key.key_range_profile,
        "perturbations": "key_x0 + 1e-16; K1, K2, K3, and N0 each +1 independently",
        "actual_key_x0_delta": format((0.3 + 1e-16) - 0.3, ".17g"),
        "runtime_environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__},
        "results_csv": "results.csv",
        "limitations": [
            "This is one image and one baseline key; it is not a security proof.",
            "The paper's reported example K values are below its separately stated 10^5 lower bound.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output_dir}")
    for row in rows:
        print(
            f"{row['changed_component']}: NPCR={row['npcr_all_channels_pct']:.8f}%, "
            f"UACI={row['uaci_all_channels_pct']:.8f}%"
        )


if __name__ == "__main__":
    main()
