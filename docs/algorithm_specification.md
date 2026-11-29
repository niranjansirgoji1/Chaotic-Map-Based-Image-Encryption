# Baseline algorithm specification

## Scope

This specification describes the existing implementation of the original 2018 paper, including its first-byte information loss. It does not modify or repair that algorithm. Inputs are RGB images represented as `uint8` arrays of shape `(height, width, 3)`.

## Encryption steps

1. Generate a float64 Chebyshev degree-4 sequence from `key_x0`, discarding `N0` iterates. Generate `height × width + 9` subsequent states.
2. Convert the first nine states into `xnq` integer values using the XOR of `K1`, `K2`, and `K3` and the floor of each state multiplied by `10^15`.
3. Sum each plaintext channel using integer arithmetic. Derive per-channel `b` values, using the all-zero special case, then derive the corresponding `a` values.
4. For R, G, and B separately, apply the one-based extended Arnold target formula and perform immediate swaps in row-major order.
5. Build one shared diffusion byte array from sequence values after the first nine. Compute `num` from the permutation parameters and key sum.
6. Flatten each channel in C/row-major order. Initialize its first cipher byte from `b + K`; chain subsequent bytes with XOR, modular addition, and the preceding cipher byte. Reshape and combine the channels.

See [equations.md](equations.md) for equations and indexing conventions.

## Decryption and loss

Decryption derives each `b` from the first ciphertext byte, recomputes `a`, inverse-diffuses indices 1 onward, sets index zero to zero, and reverses the channel swap sequence. The initial cipher byte is independent of the first permuted plaintext byte. Therefore the original equation does not encode one source byte per channel; the zero is a placeholder, and the source may or may not visibly differ if that value was already zero. The project must not describe this behavior as exact decryption.

## Key range policy

The 2018 paper states `K1`, `K2`, and `K3` are each in `[10^5, 10^12]`, but its reported experiment uses `65536`, `65535`, and `65534`. `SecretKey` supports two explicit policies:

- `key_range_profile="reproduction"` (default): accepts positive integer K values through `10^12`, preserving the reported experimental key.
- `key_range_profile="declared_paper"`: enforces `[10^5, 10^12]` for all three K values.

Both profiles require `key_x0` strictly within `(-1,1)` and `N0` in `[1000,2500]`. Reproduction profile selection is recorded in experiment metadata. These range declarations do not establish an effective cryptographic key space.

## Reproducibility and numerical assumptions

- The recurrence uses NumPy float64 trigonometric functions, `floor` for integer conversion, Python arbitrary-precision integers, and byte reduction modulo 256.
- Tiny input changes can produce very different chaotic sequences; numerical library/platform differences may therefore change later sequence values and ciphertexts.
- `key_x0 + 1e-16` is recorded using the actual binary floating-point value. It is not an exact decimal arithmetic operation.
- Plaintext sensitivity trials select one row, one column, and one RGB channel uniformly with a seeded NumPy generator, then add one modulo 256.
- Key sensitivity changes one of `key_x0`, `K1`, `K2`, `K3`, or `N0` at a time from the paper's reported example key.
- Experiment runs write to unique new directories. A requested output directory that already exists causes an error rather than replacement.

## Security limitations

Entropy, correlation, histogram variance, NPCR, UACI, and wrong-key output statistics are descriptive measurements. They do not establish resistance to known-plaintext, chosen-plaintext, chosen-ciphertext, or other attacks. A later cryptanalysis reports weaknesses and a chosen-plaintext attack for the original design under stated conditions: [Huang et al. follow-up cryptanalysis](https://doi.org/10.3390/e22050589). This project phase does not reproduce that attack. Do not claim cryptographic security based on statistical metrics.
