"""Reproducible plaintext sensitivity trials for the original 2018 scheme.

Each trial changes one randomly selected channel byte by +1 modulo 256,
encrypts both images with the same key, and records overall and per-channel
NPCR/UACI. Output is written to a new run directory; existing runs are never
overwritten.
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


def _default_output_dir(seed: int) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return PROJECT_ROOT / "results" / "experiment_runs" / f"plaintext_sensitivity_{seed}_{stamp}"


def _run_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=False)
    return path


def _metrics(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    first_channels = split_rgb(first)
    second_channels = split_rgb(second)
    result = {
        "npcr_all_channels_pct": calculate_npcr(first, second),
        "uaci_all_channels_pct": calculate_uaci(first, second),
    }
    for name, a, b in zip(("r", "g", "b"), first_channels, second_channels):
        result[f"npcr_{name}_pct"] = calculate_npcr(a, b)
        result[f"uaci_{name}_pct"] = calculate_uaci(a, b)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=PROJECT_ROOT / "data" / "input" / "lena.png")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.trials <= 0:
        parser.error("--trials must be positive")

    original = load_rgb_image(args.image)
    height, width, _ = original.shape
    rng = np.random.default_rng(args.seed)
    key = SecretKey(0.3, 65_536, 65_535, 65_534, 1000)
    baseline_cipher = encrypt_image(original, key)

    output_dir = _run_directory(args.output_dir or _default_output_dir(args.seed))
    rows: list[dict[str, object]] = []
    csv_path = output_dir / "trials.csv"
    fieldnames = [
        "trial", "row", "column", "channel",
        "npcr_all_channels_pct", "uaci_all_channels_pct",
        "npcr_r_pct", "uaci_r_pct", "npcr_g_pct", "uaci_g_pct", "npcr_b_pct", "uaci_b_pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        stream.flush()
        try:
            for trial in range(args.trials):
                row = int(rng.integers(height))
                col = int(rng.integers(width))
                channel = int(rng.integers(3))
                modified = original.copy()
                modified[row, col, channel] = (int(modified[row, col, channel]) + 1) % 256
                altered_cipher = encrypt_image(modified, key)
                result = {
                    "trial": trial + 1,
                    "row": row,
                    "column": col,
                    "channel": "RGB"[channel],
                    **_metrics(baseline_cipher, altered_cipher),
                }
                rows.append(result)
                writer.writerow(result)
                stream.flush()
        except KeyboardInterrupt:
            print(f"Interrupted after {len(rows)} completed trials; rows preserved in {csv_path}")
            if rows:
                _write_summary(args, original, key, output_dir, rows, status="interrupted")
            return

    _write_summary(args, original, key, output_dir, rows, status="complete")
    metric_names = [name for name in rows[0] if name.endswith("_pct")]
    summary = {
        name: {
            "mean": float(np.mean([float(item[name]) for item in rows])),
            "std_population": float(np.std([float(item[name]) for item in rows])),
        }
        for name in metric_names
    }
    print(f"Trials: {args.trials}; seed: {args.seed}")
    print(f"Results: {output_dir}")
    for metric, values in summary.items():
        print(f"{metric}: mean={values['mean']:.8f}, population_std={values['std_population']:.8f}")


def _write_summary(
    args: argparse.Namespace,
    original: np.ndarray,
    key: SecretKey,
    output_dir: Path,
    rows: list[dict[str, object]],
    *,
    status: str,
) -> None:
    metric_names = [name for name in rows[0] if name.endswith("_pct")]
    summary = {
        name: {
            "mean": float(np.mean([float(item[name]) for item in rows])),
            "std_population": float(np.std([float(item[name]) for item in rows])),
        }
        for name in metric_names
    }
    metadata = {
        "experiment": "plaintext_sensitivity_original_2018_algorithm",
        "source_image": str(args.image.resolve()),
        "source_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
        "image_shape_height_width_channels": list(original.shape),
        "trials": args.trials,
        "completed_trials": len(rows),
        "status": status,
        "seed": args.seed,
        "selection": "one uniformly sampled row, column, and RGB channel per trial",
        "change": "selected byte becomes (value + 1) mod 256",
        "key": {"key_x0": 0.3, "K1": 65536, "K2": 65535, "K3": 65534, "N0": 1000},
        "key_range_profile": key.key_range_profile,
        "metrics": "NPCR/UACI over all RGB bytes and separately per channel",
        "runtime_environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__},
        "summary": summary,
        "limitations": [
            "This is a project experiment; compare to the paper only with matched images and settings.",
            "NPCR/UACI are statistical measurements, not evidence of cryptographic security.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
