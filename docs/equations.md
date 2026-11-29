# Equation reference for the original algorithm

This file records the equations represented by the baseline implementation. It does not assert that the image cipher is secure. The reference paper is Huang et al., “A Simple Chaotic Map-Based Image Encryption System Using Both Plaintext Related Permutation and Diffusion,” *Entropy* 20(7), 535 (2018), DOI: [10.3390/e20070535](https://doi.org/10.3390/e20070535). The paper PDF was not present in this repository when this note was written.

## Chaotic sequence and integer values

The Chebyshev map uses degree 4:

\[
x_{n+1}=\cos(4\arccos(x_n)),\qquad x_n\in[-1,1].
\]

The implementation starts from secret `key_x0`, advances `N0` times to discard those values, and returns subsequent states as float64 values. The first nine returned values are used for key-derived values; later values supply diffusion bytes.

Let \(K_\oplus=K_1\oplus K_2\oplus K_3\). The nine values are:

\[
xnq_j=K_\oplus\oplus\lfloor 10^{15}x_j\rfloor,\quad j=0,\ldots,8.
\]

Python index `j=0` denotes the first returned state after the discarded iterations. Trigonometric evaluation is performed with NumPy float64. A polynomial form of the map can differ by a few ulps because floating-point operations round differently; later chaotic states can diverge from tiny differences.

## Plaintext-derived permutation parameters

Let \(S_R,S_G,S_B\) be exact integer sums of the byte values in each channel. For a nonzero RGB image, the implementation computes:

\[
b_R=\big((xnq_0\oplus S_R)+(xnq_1\oplus S_G)+(xnq_2\oplus S_B)\big)\bmod256,
\]

with the corresponding triples \((3,4,5)\) and \((6,7,8)\) for green and blue. For an all-zero image, the code uses the XOR-only special case specified by the paper summary in the source: `b_R=(xnq0 XOR xnq1 XOR xnq2) mod 256`, with corresponding triples for G and B.

For each channel:

\[
a=((b+1)K_\oplus)\bmod65536+1.
\]

The `+1` terms are part of the parameter convention in this implementation. Decryption obtains `b` from the first ciphertext byte because \(C_0=(b+K)\bmod256\), then recomputes `a`.

## Extended Arnold map and scan

Coordinates are converted to one-based values \(x=row+1,y=col+1\). The current code maps them as:

\[
x'=(x+(b+1)y)\bmod M+1,\qquad
y'=(ax+(a(b+1)+1)y)\bmod N+1.
\]

Pixels are traversed row-major. At each location, the value at the current location is immediately swapped with the value at the mapped target. Inversion applies exactly those swaps in reverse traversal order. This is a sequential-swap algorithm; it is not equivalent to assigning every source pixel to a target in one simultaneous scatter operation.

## Diffusion and inversion

For pixel count \(L=MN\), the diffusion bytes are constructed from the `L` chaotic values after the first nine:

\[
D(i)=\lfloor x_{i+9}K_\oplus\rfloor\bmod256,\quad i=0,\ldots,L-1.
\]

The shared integer is:

\[
num=(a_Rb_R+a_Gb_G+a_Bb_B)\oplus(K_1+K_2+K_3).
\]

For each channel, initialization and chained diffusion are:

\[
C(0)=(b+K)\bmod256,
\]
\[
C(i)=\big(((P(i)\oplus D(i))+num)\bmod256\big)\oplus C(i-1),\quad i=1,\ldots,L-1.
\]

The first output byte contains no information about \(P(0)\). The array element `D(0)` is consequently not used by the chained equation. For later indices, inverse diffusion is:

\[
P(i)=\big(((C(i)\oplus C(i-1))-num)\bmod256\big)\oplus D(i),\quad i=1,\ldots,L-1.
\]

Index zero is set to the placeholder value zero. After inverse permutation, the unknown permuted byte corresponds to one source location per channel. Exact decryption is not provided by these equations.

## Image metrics

For a 256-bin histogram \(H\), the paper-style histogram variance is population variance:

\[
var(H)=\frac{1}{256}\sum_{j=0}^{255}(H_j-\bar H)^2.
\]

Four directional Pearson correlations are measured separately within each channel: horizontal, vertical, main diagonal (top-left to bottom-right), and anti-diagonal (top-right to bottom-left). The reported implementation uses the same finite adjacent-pair sample for each direction, with the two arrays flattened before correlation.

NPCR and UACI are available for equal-shaped arrays. For paper comparisons, calculate these per channel with the paper's perturbation and trial protocol. A single RGB-wide aggregate is a separate statistic and should not be compared directly with per-channel paper table entries.
