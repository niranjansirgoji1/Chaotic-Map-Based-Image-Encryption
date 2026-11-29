"""Run a visual encryption/decryption experiment for the original 2018 algorithm."""

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from decryption import decrypt_image
from encryption import encrypt_image
from image_utils import load_rgb_image, save_rgb_image
from key_generation import SecretKey


SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def _select_input_image(input_directory: Path) -> Path:
    """Return the first supported image in deterministic filename order."""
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


def main() -> None:
    """Encrypt, decrypt, save, and report one deterministic input-image experiment."""
    input_path = _select_input_image(PROJECT_ROOT / "data" / "input")
    encrypted_path = PROJECT_ROOT / "data" / "encrypted" / f"{input_path.stem}_encrypted.png"
    decrypted_path = PROJECT_ROOT / "data" / "decrypted" / f"{input_path.stem}_decrypted.png"
    secret_key = SecretKey(key_x0=0.3, K1=65536, K2=65535, K3=65534, N0=1000)

    original = load_rgb_image(input_path)
    encrypted = encrypt_image(original, secret_key)
    decrypted = decrypt_image(encrypted, secret_key)

    save_rgb_image(encrypted, encrypted_path)
    save_rgb_image(decrypted, decrypted_path)

    different_bytes = int(np.count_nonzero(original != decrypted))
    different_pixels = int(np.count_nonzero(np.any(original != decrypted, axis=2)))
    height, width, _ = original.shape

    print("Visual encryption/decryption experiment")
    print(f"Input image: {input_path}")
    print(f"Image dimensions: {width} x {height}")
    print(f"Encrypted image: {encrypted_path}")
    print(f"Decrypted image: {decrypted_path}")
    print("Encrypted image generated: yes")
    print("Decrypted image generated: yes")
    print(f"Original and decrypted images exactly identical: {np.array_equal(original, decrypted)}")
    print(f"Different byte values: {different_bytes}")
    print(f"Different pixel positions: {different_pixels}")
    print(
        "Note: differences are expected because the original 2018 diffusion equation "
        "does not encode the first permuted plaintext value of each RGB channel."
    )


if __name__ == "__main__":
    main()
