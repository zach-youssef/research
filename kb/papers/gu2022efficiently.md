---
id: gu2022efficiently
title: Efficiently Modeling Long Sequences with Structured State Spaces
authors: [Albert Gu, Karan Goel, Christopher Ré]
year: 2022
venue: ICLR 2022
url: https://arxiv.org/abs/2111.00396
arxiv: 2111.00396
doi:
pdf_sha256: 872b4ef302312d04ef4d55610613c0e59da32c443a2e38552d7cebb7dc3636fa
tags: [s4, state-space-model, hippo, long-range-dependencies, linear-recurrence, sequence-model]
area: memory
area2:
status: read
read: 2026-12-05
---

# Efficiently Modeling Long Sequences with Structured State Spaces

## TL;DR

S4 is a linear state-space layer that trains as one long convolution and runs as a recurrence with
a fixed-size state. A structured (HiPPO-initialised) state matrix makes it cheap; it leads the Long
Range Arena, solves the 16k-step Path-X, and generates about 60x faster than a vanilla Transformer.

## Problem

RNNs, CNNs and Transformers all struggle with dependencies over 10,000 steps or more (p. 1). A
deep state-space model with special state matrices (the LSSL, Gu et al. 2021) handled them, but
needed O(N^2 L) operations and O(NL) space for state size N and length L, and the theoretically
faster algorithms were numerically unstable (p. 2, App. B).

## Method

**The idea for a transformer reader.** A classic RNN is h_k = tanh(W h_{k-1} + U u_k): cheap per
step, but trained one step after another, with gradients that vanish or explode over long spans.
(This sentence is background, not from the paper.) S4 drops the nonlinearity inside the
recurrence, which lets the whole sequence be computed in parallel, and puts nonlinearity between
layers instead.

- **Continuous state-space model:** x'(t) = A x(t) + B u(t), y(t) = C x(t) + D u(t). u is a
  scalar input signal, x an N-dim memory, y a scalar output. A says how memory evolves, B how
  input is written into it, C how it is read out; D is a plain skip connection (Eq. 1, p. 3).
- **Recurrent view (inference):** with step size Δ and the bilinear method,
  x_k = Ā x_{k-1} + B̄ u_k, y_k = C x_k, where Ā = (I - Δ/2 A)^-1 (I + Δ/2 A) and
  B̄ = (I - Δ/2 A)^-1 Δ B (Eq. 3, p. 4). x_k is the hidden state: constant work and memory per
  new step (p. 10).
- **Convolutional view (training):** because Ā, B̄, C don't depend on the input or time,
  unrolling gives y = K̄ * u with K̄ = (C B̄, C Ā B̄, C Ā^2 B̄, …), one long causal convolution
  computed with FFTs. The difficulty is computing K̄ (Eq. 4, Eq. 5, p. 4).
- **Why long memory works:** a generic linear system's gradients scale exponentially with length
  (vanishing/exploding), and a basic SSM performs very poorly. HiPPO theory gives a matrix that
  makes x a compressed memory of the input history: A_nk = -(2n+1)^1/2 (2k+1)^1/2 for n > k,
  -(n+1) for n = k, 0 for n < k (Eq. 2, p. 3-4). Prior work (LSSL) saw sequential MNIST go from
  60% to 98% on changing a random A to this one (p. 4).
- **Why it can be fast:** diagonalising HiPPO directly needs entries up to 2^(4N/3), which is
  unusable (Lemma 3.2, p. 5). It is instead "normal plus low rank": A = V (Λ - ...) V* with V
  unitary and a rank 1 or 2 correction (Thm. 1, p. 6). K̄'s spectrum is evaluated at roots of
  unity, the Woodbury identity handles the low-rank term, and what is left is a Cauchy kernel;
  an inverse FFT gives K̄ (Alg. 1, p. 6).
- **Layer:** each SSM has 5N trainable parameters (Λ, P, Q, B, C), plus the step size Δ learned
  with them (p. 7, p. 26). H independent SSMs, one per feature channel, are mixed by a
  position-wise linear layer, with nonlinearities between layers: like a depthwise-separable CNN
  with global kernels (Sec. 3.4, p. 7).
- **Stability fix from follow-up work:** this version can be numerically unstable when A has
  eigenvalues in the right half-plane; a later change uses Λ - P P* (p. 7).

Complexity, for length L, batch B, width H (state size tied to H; tildes are log factors)
(Table 1, p. 7):

| | Recurrence | Attention | S4 |
|---|---|---|---|
| Training compute | BLH^2 | B(L^2 H + L H^2) | BH(H~ + L~) + B L~ H |
| Training space | BLH | B(L^2 + HL) | BLH |
| Parallel in training | no | yes | yes |
| One inference step | H^2 | L^2 H + H^2 L | H^2 |

## Assumptions

- A1: the SSM's matrices and step size are fixed over the sequence and independent of the input
  (linear time-invariant), which the convolutional view needs (Sec. 2.4, p. 4)
- A2: the state matrix is diagonal plus low rank, e.g. a HiPPO matrix in that form (Thm. 1, Sec. 3.3,
  p. 6)
- A3: the input is a uniformly sampled sequence, read as samples of a continuous signal at step Δ
  (Sec. 2.3, p. 4)
- A4: speed and memory figures are from a single A100 GPU (App. D.1, p. 25, App. D.3.3, p. 28)
- A5: results are on the paper's supervised classification, density estimation, language modelling
  and forecasting benchmarks, with per-task hyperparameters (Table 11, p. 27, App. D)

## Claims

- C1: One step of the S4 recurrence costs O(N) for state size N, at any step size [A2, A3]
  (Thm. 2, p. 6)
- C2: The convolution kernel K̄ takes Õ(N+L) operations and O(N+L) space, via 4 Cauchy multiplies
  [A1, A2] (Thm. 3, p. 6)
- C3: Against the LSSL (one layer, forward and backward), S4 is 1.9x, 6.7x and 29.6x faster and
  uses 42x, 133x and 392x less memory at width 128, 256, 512 (S4: 4.77, 3.07, 4.75 ms and 5.3,
  12.6, 33.5 MB) [A2, A4] (Table 2, p. 8, App. D.1, p. 25)
- C4: Parameter-matched at about 600k, S4 runs at 1.58x a Transformer's training speed with 0.43x
  its memory at length 1024, and 5.19x with 0.091x at length 4096; Linear Transformer is as fast or
  faster and uses less memory at both [A4, A5] (Table 3, p. 8, p. 26)
- C5: On Long Range Arena S4 beats every listed baseline on all six tasks: ListOps 59.60, Text
  86.82, Retrieval 90.90, Image 88.65, Pathfinder 94.20, Path-X 96.35, average 86.09 against
  59.37 for the best baseline (Luna-256). These are updated results from follow-up work; the
  original ones were 58.35, 76.02, 87.09, 87.26, 86.05, 88.10, average 80.48 [A5]
  (Table 4, p. 8, Table 10, p. 26, App. D.5, p. 30)
- C6: Path-X (length 16384, chance 50%) is failed by all prior models listed; S4 solves it, and its
  learned kernels in higher layers span the whole context [A3, A5] (Sec. 4.2, p. 9, Fig. 2, p. 8)
- C7: On raw 16000-sample speech (10-class Speech Commands) S4 gets 98.32%, above a specialised
  WaveGAN discriminator (96.25%) that has about 90x its parameters (26.3M vs 0.3M); on MFCC
  features S4 gets 93.96%, below CKConv's 95.3% [A5] (Table 5, p. 9, p. 27)
- C8: Tested at half the sampling rate without retraining, only by changing Δ, S4 gets 96.30% on
  raw speech [A3, A5] (Table 5, p. 9, p. 10)
- C9: Pixel-by-pixel classification: sequential MNIST 99.63, permuted MNIST 98.70 (LSSL 98.76 is
  higher), sequential CIFAR 91.13; the LSTM baseline has 98.9, 95.11, 63.01 and the Transformer
  98.9, 97.9, 62.2 [A5] (Table 6, p. 9)
- C10: On sequential CIFAR-10 S4 (7.9M parameters) against 2-D ResNet18 (11.0M): 93.16 vs 95.62
  with augmentation, 91.12 vs 89.46 without, and 90.46 vs 79.52 with their normalisation types
  swapped [A5] (p. 11, p. 29)
- C11: CIFAR-10 density estimation: 2.92 bits/dim (base) and 2.85 (large) with no 2-D bias, against
  2.80 for Sparse Transformer; generation 20.84 and 3.36 images/s against 0.32 for the Transformer
  [A4, A5] (Table 7, p. 10)
- C12: WikiText-103: S4 (249M) has test perplexity 20.95 against 20.51 for the Transformer (247M),
  better than the attention-free baselines (best listed TaLK Conv 23.3), and generates 48K against
  0.8K tokens/s (60x) [A4, A5] (Table 8, p. 10, App. D.3.2, p. 28)
- C13: Run as a recurrence, S4 needs constant memory and computation per time step, unlike standard
  autoregressive models whose cost grows with context [A1] (p. 10)
- C14: On time-series forecasting (25 univariate and 25 multivariate settings over 5 tasks) the
  paper reports S4 best on 40 of 50 settings, "reducing MSE by 37%" on 30-day weather forecasting
  with no baseline named (reader's arithmetic on univariate Table 9, S4 0.245: 37% below LogTrans
  0.388, but 32% below Informer 0.359) [A5] (p. 10, p. 11, Table 9, Table 13-14, pp. 31-32)
- C15: Training A, not freezing it, improves train and validation accuracy for every initialisation;
  with trained A all reach perfect training accuracy but validation accuracies differ by over 15
  points, HiPPO best (sequential CIFAR-10, at most 100K parameters) [A5] (Sec. 4.4, p. 11, Fig. 3,
  p. 12)
- C16: A random matrix in the same normal-plus-low-rank form does not do well, so the gain comes
  mainly from the HiPPO initialisation rather than the parameterisation; with dropout 0.1, full S4
  reaches 84.27% test accuracy with 100K parameters [A5] (Sec. 4.4, p. 11, Fig. 4, p. 12)

## Implementation notes

- The released implementation computes the Cauchy kernel with the naive O(NL) algorithm (pykeops),
  not the near-linear one of C2 (source: p. 16)
- C can be learned as C~ = (I - Ā^L)* C directly, saving a step (source: p. 24)
- AdamW, plateau schedule; learning rate of the SSM parameters (Λ, P, Q, B, C, Δ) capped at 0.001;
  N = 64 and mean pooling over length for LRA (source: p. 26)
- LRA depth 4-6, width 64-512; per-task values in Table 11 (source: Table 11, p. 27)
- For new code, use the Λ - P P* form (source: p. 7)
- Code: github.com/HazyResearch/state-spaces (source: footnote 1, p. 1); not read
- Licence of the copy read: arXiv non-exclusive distribution licence, v3 (source: arXiv abstract
  page, 2026-12-05)
- For game agents: per frame, a layer keeps H states of size N and does fixed work, however long
  the episode; online use needs a causal model and resetting the state at episode boundaries
  (source: assumption, from Sec. 2.3, p. 4 and p. 10; the paper has no RL experiments)

## Limitations / open questions

- Still behind Transformers on language modelling; the authors suggest it may not suit all data and
  propose combining it with other models (p. 16).
- A fixed linear system can't choose what to keep based on content (reader's note; this is what
  Mamba, gu2024mamba, sets out to change).
- The generation-speed baseline for WikiText excludes embedding and softmax time while S4's number
  includes them, which favours the Transformer (p. 29).
- Internal inconsistencies from the updated results: text still says LRA average 80.48% and Path-X
  88% (p. 2, p. 9) while Table 4 shows 86.09 and 96.35; language-model gap "within 0.8" (p. 10)
  while Table 8 shows 0.44; sequential CIFAR 91.12 (p. 11) vs 91.13 (Table 6).
- Reader's recount of the forecasting tables: S4 has the lowest MSE in 18 of 25 univariate and 18 of
  25 multivariate settings (36 of 50). The tables' "Count" rows say 22 and 18, which sum to the
  claimed 40; the univariate 22 doesn't match the bold MSE cells (p. 31, p. 32).
- Eq. 2 is called HiPPO-LegT on p. 19 and HiPPO-LegS on p. 20 and p. 30.
- The Speech Commands results use a 10-class subset; the authors ask that later work cite the
  35-class results of a follow-up instead (p. 30).
- Open question: behaviour with episode resets, irregular frame timing or RL training is untested.

## Related

- related [[vaswani2017attention]]: the attention model S4 is compared with.
- related [[he2016deep]]: residual networks; S4 compares with a 2-D ResNet-18 on CIFAR (C10); the
  paper names ResNet18 but doesn't cite He et al.
- related [[samsami2024mastering]]: uses state-space layers inside a world model for memory tasks.
- related [[hochreiter1997long]]: LSTM, cited for the LSTM baseline on pixel sequences (C9).
- related [[pascanu2013difficulty]]: cited for the vanishing/exploding gradients problem.
- related: Mamba (gu2024mamba), which makes the SSM parameters depend on the input.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
