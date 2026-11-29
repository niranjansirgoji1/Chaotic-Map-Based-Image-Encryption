# Chaotic Image Encryption Reproduction

This project reproduces the image encryption method described in:

> Linqing Huang, Shuting Cai, Mingqing Xiao, and Xiaoming Xiong, “A Simple Chaotic Map-Based Image Encryption System Using Both Plaintext Related Permutation and Diffusion,” *Entropy*, 20(7), 535 (2018). [https://doi.org/10.3390/e20070535](https://doi.org/10.3390/e20070535)

The implementation includes Chebyshev sequence generation, plaintext-related RGB permutation, chained byte diffusion, decryption, image metrics, and evaluation scripts. See [`docs/paper_summary.md`](docs/paper_summary.md), [`docs/equations.md`](docs/equations.md), and [`docs/algorithm_specification.md`](docs/algorithm_specification.md) for reproduction details and assumptions.

## Setup

Run these commands from the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy Pillow matplotlib
```

The `requirements.txt` file is currently empty, so dependencies are listed directly above.

## Run the image evaluation

Place a PNG, JPG, JPEG, or BMP image in `data/input`. The included sample is `data/input/lena.png`. Then run:

```powershell
python experiments/run_evaluation.py
```

The script selects the first supported image alphabetically in `data/input`, encrypts it, decrypts it with the original and a modified key, calculates evaluation metrics, and prints a report. Outputs are saved to:

- `data/encrypted/` — encrypted image
- `data/decrypted/` — correctly keyed and wrong-key decrypted images
- `data/results/` — histogram images and a text evaluation summary

## Optional sensitivity experiments

```powershell
python experiments/run_plaintext_sensitivity.py
python experiments/run_key_sensitivity.py
```

Both scripts use `data/input/lena.png` by default and write each run to a new folder under `results/experiment_runs`. To use a different image, pass `--image path\to\image.png`. Plaintext sensitivity accepts `--trials` and `--seed`; run a script with `--help` to see its options.

## Important limitations

- This is a research reproduction of the published algorithm, not production encryption software.
- Under the paper's first diffusion equation, the initial cipher byte in each channel does not encode the corresponding first plaintext byte. Decryption therefore uses a zero placeholder at that position and may not reproduce the input exactly. The evaluation reports this loss.
- Statistical metrics such as entropy, correlation, NPCR, and UACI do not prove cryptographic security. See the project notes for the reported cryptanalysis and limitations.
