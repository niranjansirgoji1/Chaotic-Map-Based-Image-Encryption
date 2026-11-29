"""Evaluate the original 2018 encryption implementation on one input image."""

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from decryption import decrypt_image
from encryption import encrypt_image
from image_utils import load_rgb_image, save_rgb_image, split_rgb
from key_generation import SecretKey
from metrics import (
    calculate_adjacent_pixel_correlation,
    calculate_entropy,
    calculate_histogram_variance,
    calculate_mse,
    calculate_npcr,
    calculate_psnr,
    calculate_uaci,
)
from visualization import save_rgb_histogram


SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
CHANNEL_NAMES = ("R", "G", "B")
DIRECTIONS = ("horizontal", "vertical", "diagonal", "anti_diagonal")


def _select_input_image(input_directory: Path) -> Path:
    """Select the first supported image in deterministic filename order."""
    if not input_directory.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_directory}")
    candidates = sorted(
        (path for path in input_directory.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES),
        key=lambda path: path.name.lower(),
    )
    if not candidates:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise FileNotFoundError(f"No supported input image found in {input_directory} ({supported})")
    return candidates[0]


def _calculate_channel_metrics(
    channels: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, tuple[float, float, dict[str, float]]]:
    """Calculate entropy, histogram variance, and correlations per RGB channel."""
    metrics: dict[str, tuple[float, float, dict[str, float]]] = {}
    for name, channel in zip(CHANNEL_NAMES, channels):
        correlations = {
            direction: calculate_adjacent_pixel_correlation(channel, direction) for direction in DIRECTIONS
        }
        metrics[name] = (
            calculate_entropy(channel),
            calculate_histogram_variance(channel),
            correlations,
        )
    return metrics


def _print_channel_metrics(
    label: str, metrics: dict[str, tuple[float, float, dict[str, float]]]
) -> None:
    """Print previously calculated entropy and correlation values for RGB channels."""
    print(f"{label} channel metrics")
    for name in CHANNEL_NAMES:
        entropy, histogram_variance, correlations = metrics[name]
        print(f"  {name} entropy: {entropy:.10f}")
        print(f"  {name} histogram variance: {histogram_variance:.10f}")
        for direction in DIRECTIONS:
            print(f"  {name} {direction} correlation: {correlations[direction]:.10f}")


def _build_summary(
    input_path: Path,
    width: int,
    height: int,
    original_metrics: dict[str, tuple[float, float, dict[str, float]]],
    encrypted_metrics: dict[str, tuple[float, float, dict[str, float]]],
    plaintext_npcr: float,
    plaintext_uaci: float,
    key_npcr: float,
    key_uaci: float,
    correct_different_bytes: int,
    correct_different_pixels: int,
    correct_mse: float,
    correct_psnr: float,
    wrong_different_bytes: int,
    wrong_different_pixels: int,
    wrong_mse: float,
    wrong_psnr: float,
) -> str:
    """Build a report-ready consolidated experiment summary without recalculation."""
    lines = [
        "# Summary of experimental results",
        "",
        f"Image filename: {input_path.name}",
        f"Image dimensions: {width} x {height}",
        "",
        "## Entropy summary",
        "Image            R entropy       G entropy       B entropy",
        "Original         " + "  ".join(f"{original_metrics[name][0]:.10f}" for name in CHANNEL_NAMES),
        "Encrypted        " + "  ".join(f"{encrypted_metrics[name][0]:.10f}" for name in CHANNEL_NAMES),
        "",
        "## Histogram variance summary (population variance over 256 bins)",
        "Image            R variance      G variance      B variance",
        "Original         " + "  ".join(f"{original_metrics[name][1]:.10f}" for name in CHANNEL_NAMES),
        "Encrypted        " + "  ".join(f"{encrypted_metrics[name][1]:.10f}" for name in CHANNEL_NAMES),
        "",
        "## Adjacent pixel correlation summary",
        "Channel  Direction   Original correlation  Encrypted correlation",
    ]
    for name in CHANNEL_NAMES:
        for direction in DIRECTIONS:
            lines.append(
                f"{name:<12} {direction:<14} {original_metrics[name][2][direction]:>20.10f}"
                f"  {encrypted_metrics[name][2][direction]:>21.10f}"
            )
    lines.extend(
        [
            "",
            "## Differential sensitivity summary",
            "Experiment                         NPCR (%)        UACI (%)",
            f"One-byte plaintext modification    {plaintext_npcr:>12.10f}  {plaintext_uaci:>12.10f}",
            f"K1 + 1 encryption key modification {key_npcr:>12.10f}  {key_uaci:>12.10f}",
            "",
            "## Decryption summary",
            "Experiment          Different bytes    Different pixels    MSE            PSNR",
            f"Correct key         {correct_different_bytes:>15}  {correct_different_pixels:>18}"
            f"  {correct_mse:>12.10f}  {correct_psnr:>12.10f}",
            f"Wrong key           {wrong_different_bytes:>15}  {wrong_different_pixels:>18}"
            f"  {wrong_mse:>12.10f}  {wrong_psnr:>12.10f}",
            "",
            "## Recovery observation",
            "The faithful implementation recovers all image values except one unrecoverable "
            "value per RGB channel under the original paper's first diffusion formulation. "
            f"In this experiment, this produced exactly {correct_different_bytes} differing "
            f"byte values at {correct_different_pixels} pixel positions.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Run encryption, decryption, output saving, and metric reporting."""
    input_path = _select_input_image(PROJECT_ROOT / "data" / "input")
    encrypted_path = PROJECT_ROOT / "data" / "encrypted" / f"{input_path.stem}_encrypted.png"
    decrypted_path = PROJECT_ROOT / "data" / "decrypted" / f"{input_path.stem}_decrypted.png"
    wrong_key_decrypted_path = (
        PROJECT_ROOT / "data" / "decrypted" / f"{input_path.stem}_wrong_key_decrypted.png"
    )
    original_histogram_path = PROJECT_ROOT / "data" / "results" / f"{input_path.stem}_original_histogram.png"
    encrypted_histogram_path = PROJECT_ROOT / "data" / "results" / f"{input_path.stem}_encrypted_histogram.png"
    summary_path = PROJECT_ROOT / "data" / "results" / f"{input_path.stem}_evaluation_summary.txt"
    key_original = SecretKey(key_x0=0.3, K1=65536, K2=65535, K3=65534, N0=1000)
    secret_key = key_original

    original = load_rgb_image(input_path)
    modified = original.copy()
    original_plaintext_value = int(original[0, 0, 0])
    modified[0, 0, 0] = (int(modified[0, 0, 0]) + 1) % 256
    modified_plaintext_value = int(modified[0, 0, 0])

    cipher_original_key = encrypt_image(original, key_original)
    encrypted = cipher_original_key
    wrong_key = SecretKey(key_x0=0.3, K1=65537, K2=65535, K3=65534, N0=1000)
    modified_encrypted = encrypt_image(modified, secret_key)
    cipher_modified_key = encrypt_image(original, wrong_key)
    decrypted = decrypt_image(encrypted, secret_key)
    wrong_key_decrypted = decrypt_image(encrypted, wrong_key)
    save_rgb_image(encrypted, encrypted_path)
    save_rgb_image(decrypted, decrypted_path)
    save_rgb_image(wrong_key_decrypted, wrong_key_decrypted_path)
    save_rgb_histogram(original, original_histogram_path, "Original RGB Channel Histograms")
    save_rgb_histogram(encrypted, encrypted_histogram_path, "Encrypted RGB Channel Histograms")

    original_channels = split_rgb(original)
    encrypted_channels = split_rgb(encrypted)
    original_metrics = _calculate_channel_metrics(original_channels)
    encrypted_metrics = _calculate_channel_metrics(encrypted_channels)
    different_bytes = int(np.count_nonzero(original != decrypted))
    different_pixels = int(np.count_nonzero(np.any(original != decrypted, axis=2)))
    differential_bytes = int(np.count_nonzero(encrypted != modified_encrypted))
    correct_mse = calculate_mse(original, decrypted)
    correct_psnr = calculate_psnr(original, decrypted)
    wrong_key_different_bytes = int(np.count_nonzero(original != wrong_key_decrypted))
    wrong_key_different_pixels = int(np.count_nonzero(np.any(original != wrong_key_decrypted, axis=2)))
    wrong_key_mse = calculate_mse(original, wrong_key_decrypted)
    wrong_key_psnr = calculate_psnr(original, wrong_key_decrypted)
    wrong_key_npcr = calculate_npcr(original, wrong_key_decrypted)
    wrong_key_uaci = calculate_uaci(original, wrong_key_decrypted)
    plaintext_npcr = calculate_npcr(encrypted, modified_encrypted)
    plaintext_uaci = calculate_uaci(encrypted, modified_encrypted)
    key_differential_bytes = int(np.count_nonzero(cipher_original_key != cipher_modified_key))
    key_npcr = calculate_npcr(cipher_original_key, cipher_modified_key)
    key_uaci = calculate_uaci(cipher_original_key, cipher_modified_key)
    height, width, _ = original.shape
    summary = _build_summary(
        input_path,
        width,
        height,
        original_metrics,
        encrypted_metrics,
        plaintext_npcr,
        plaintext_uaci,
        key_npcr,
        key_uaci,
        different_bytes,
        different_pixels,
        correct_mse,
        correct_psnr,
        wrong_key_different_bytes,
        wrong_key_different_pixels,
        wrong_key_mse,
        wrong_key_psnr,
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary + "\n", encoding="utf-8")

    print("Original 2018 Chaotic Image Encryption Evaluation")
    print("=" * 54)
    print(f"Input image: {input_path}")
    print(f"Image dimensions: {width} x {height}")
    print(f"Encrypted output: {encrypted_path}")
    print(f"Decrypted output: {decrypted_path}")
    print(f"Wrong-key decrypted output: {wrong_key_decrypted_path}")
    print()
    print("Histogram visualizations")
    print("-" * 24)
    print(f"Original histogram: {original_histogram_path}")
    print(f"Encrypted histogram: {encrypted_histogram_path}")
    print()
    _print_channel_metrics("Original", original_metrics)
    print()
    _print_channel_metrics("Encrypted", encrypted_metrics)
    print()
    print("Original vs. decrypted image")
    print(f"  Exactly identical: {np.array_equal(original, decrypted)}")
    print(f"  Different byte values: {different_bytes}")
    print(f"  Different pixel positions: {different_pixels}")
    print(f"  MSE: {correct_mse:.10f}")
    print(f"  PSNR: {correct_psnr:.10f}")
    print()
    print("Wrong-key decryption analysis")
    print("-" * 29)
    print(f"Correct K1: {key_original.K1}")
    print(f"Wrong K1: {wrong_key.K1}")
    print("Key change: +1")
    print(f"Different byte values: {wrong_key_different_bytes}")
    print(f"Different pixel positions: {wrong_key_different_pixels}")
    print(f"MSE: {wrong_key_mse:.10f}")
    print(f"PSNR: {wrong_key_psnr:.10f}")
    print(f"NPCR: {wrong_key_npcr:.10f} %")
    print(f"UACI: {wrong_key_uaci:.10f} %")
    print()
    print("Recovery differences")
    differing_positions = np.argwhere(original != decrypted)
    if differing_positions.size == 0:
        print("None")
    else:
        for row, col, channel_index in differing_positions:
            channel_name = CHANNEL_NAMES[int(channel_index)]
            print(f"Pixel ({row}, {col}), channel {channel_name}:")
            print(f"Original: {int(original[row, col, channel_index])}")
            print(f"Decrypted: {int(decrypted[row, col, channel_index])}")
            print()
    print("Plaintext differential analysis")
    print("-" * 31)
    print("Modified plaintext location: (row=0, col=0, channel=R)")
    print(f"Original plaintext value: {original_plaintext_value}")
    print(f"Modified plaintext value: {modified_plaintext_value}")
    print(f"Cipher NPCR: {plaintext_npcr:.10f} %")
    print(f"Cipher UACI: {plaintext_uaci:.10f} %")
    print(f"Differing ciphertext bytes: {differential_bytes} / {encrypted.size}")
    print()
    print("Key sensitivity analysis")
    print("-" * 24)
    print("Modified key component: K1")
    print(f"Original K1: {key_original.K1}")
    print(f"Modified K1: {wrong_key.K1}")
    print("Key change: +1")
    print(f"Cipher NPCR: {key_npcr:.10f} %")
    print(f"Cipher UACI: {key_uaci:.10f} %")
    print(f"Differing ciphertext bytes: {key_differential_bytes} / {cipher_original_key.size}")
    print()
    print(summary)
    print(f"Summary file: {summary_path}")
    print()
    print(
        "Note: the original paper's first diffusion equation does not encode one "
        "first permuted plaintext value per RGB channel; observed recovery differences "
        "are therefore reported without correction."
    )


if __name__ == "__main__":
    main()
