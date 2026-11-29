# Paper and reproduction notes

## Reference

Linqing Huang, Shuting Cai, Mingqing Xiao, and Xiaoming Xiong, “A Simple Chaotic Map-Based Image Encryption System Using Both Plaintext Related Permutation and Diffusion,” *Entropy* 20(7), 535 (2018). [DOI: 10.3390/e20070535](https://doi.org/10.3390/e20070535).

The original PDF is not stored in this project. See [equations.md](equations.md) for the equations and indexing interpreted by the implementation, and [algorithm_specification.md](algorithm_specification.md) for its pipeline and assumptions.

## Reproduced baseline

The source implements Chebyshev sequence generation, plaintext-derived RGB permutation parameters, extended Arnold sequential swaps, chained byte diffusion, inverse operations, RGB metrics, and end-to-end image processing. The automated tests verify those implementation behaviors. Independent fixed test vectors now cover representative sequence values, derived values, permutation scan order, and diffusion arithmetic.

## Known loss

The paper's first cipher value per channel is initialized from a permutation parameter and key, without the first permuted plaintext byte. The inverse cannot derive that byte from the ciphertext and key under the published equation alone. The implementation uses zero as a placeholder. The result is not byte-exact decryption in general; no compensating recovery logic is included.

## Key range inconsistency

The paper states `K1`–`K3` ranges of `[10^5,10^12]`, but the experimental key set is `(65536,65535,65534)`. The code therefore makes this choice explicit: its default reproduction profile preserves the reported key while bounding K values above by `10^12`; a strict declared-paper profile applies the stated lower bound. Results should record which profile was used.

## Experiment interpretation

The original paper reports multiple test images and repeated sensitivity trials. Project results are directly comparable only when the image content and dimensions, perturbation protocol, channel handling, key values, metric definitions, trial count, and runtime environment match. The new seeded sensitivity scripts record those settings and save raw trials. One run with one image and one key is a reproducible project measurement, not a general result.

The original evaluation outputs remain under `data/results`. New sensitivity runs are written under `results/experiment_runs` in unique directories; the scripts refuse to overwrite existing runs. Current scripts implement plaintext sensitivity and one-component key sensitivity. Other empty experiment entry points remain future work.

## Security caveat

Statistical measurements such as entropy, histogram flatness, correlation, NPCR, and UACI do not prove cryptographic security. A follow-up paper, “Cryptanalysis and Improvement of a Chaotic Map-Based Image Encryption System Using Both Plaintext Related Permutation and Diffusion,” reports weaknesses and a chosen-plaintext attack under stated assumptions ([DOI: 10.3390/e22050589](https://doi.org/10.3390/e22050589)). This project has not yet reproduced that attack or completed a security evaluation.
