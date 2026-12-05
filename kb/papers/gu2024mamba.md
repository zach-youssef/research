---
id: gu2024mamba
title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
authors: [Albert Gu, Tri Dao]
year: 2024
venue: COLM 2024
url: https://arxiv.org/abs/2312.00752
arxiv: 2312.00752
doi:
pdf_sha256: adf70ed1803c85b1899dec3e21f3af0b124411439e8654b840ea65f7b9f52b2e
tags: [mamba, selective-state-space-model, linear-recurrence, parallel-scan, long-context, sequence-model]
area: memory
area2:
status: read
read: 2026-12-05
---

# Mamba: Linear-Time Sequence Modeling with Selective State Spaces

## TL;DR

Mamba makes a state-space recurrence's step size, input and output weights depend on the current
token and computes it with a GPU parallel scan. It reports Transformer-quality language models up
to 1.3B in scaling laws, 4-5x inference throughput, and gains from context up to 1M steps.

## Problem

Attention keeps the whole context (the KV cache), so generation cost grows with length and training
is quadratic. Recurrent models have a fixed state, hence constant-time steps and linear-time
training, but are only as good as what the state manages to keep (p. 5). Earlier structured SSMs
(S4 and relatives) used the same dynamics at every step so they could run as convolutions; they
couldn't keep or ignore an input based on its content and did poorly on text (p. 2, p. 5).

## Method

- **SSM base** (see [[gu2022efficiently]]): h_t = Ā h_{t-1} + B̄ x_t, y_t = C h_t, a linear
  recurrence. Here A is diagonal and discretised with step Δ by zero-order hold: Ā = exp(Δ A),
  B̄ = (Δ A)^-1 (exp(Δ A) - I) Δ B (Eq. 2, Eq. 4, pp. 3-4). Each of D channels has its own N-dim
  state.
- **Selection** (the new part): B, C and Δ are computed from the current input,
  B = Linear(x), C = Linear(x), Δ = softplus(parameter + broadcast(Linear(x))); A stays
  input-independent (Alg. 2, pp. 5-6). Roles: Δ says how much to forget the state and take the
  current input (large Δ resets, small Δ keeps the state and ignores the input); B controls what
  is written into the state; C what is read out (p. 9).
- **Relation to gated RNNs:** with N = 1, A = -1, B = 1 the recurrence is exactly
  g_t = sigmoid(Linear(x_t)), h_t = (1 - g_t) h_{t-1} + g_t x_t, a classic gate: g near 0 keeps
  memory, g near 1 overwrites it (Thm. 1, p. 8, App. C). Differences from older gated linear RNNs
  (QRNN, SRU): a state of size N > 1 per channel and input-dependent B, C (App. B.3, p. 26).
- **Vanishing gradients (the authors' account):** older RNNs suffered from slow sequential
  computation and vanishing gradients; a parallel scan addresses the first for some, and the
  careful parameterisation and initialisation from SSM theory address the second (p. 26).
- **Training in parallel:** with input-dependent dynamics the convolution trick is lost. The
  recurrence is still linear in h, so a work-efficient parallel scan computes it. The GPU kernel
  keeps the large per-step state only in on-chip memory (kernel fusion) and recomputes it in the
  backward pass; cost O(BLDN), linear in length L (p. 7, App. D).
- **Block:** project D to E·D (E = 2), short 1-D convolution, SiLU, selective SSM, multiply by a
  SiLU-activated second branch, project back; optional LayerNorm; stacked with normalisation and
  residuals, with no attention and no MLP blocks. Two Mamba blocks match one Transformer layer's
  parameters (Fig. 3, pp. 7-8).
- **Defaults:** real-valued states, A_n = -(n+1) (S4D-Real); complex S4D-Lin only for audio
  (p. 9, p. 14).

## Assumptions

- A1: the model is causal and recurrent, reading the sequence in one direction (Sec. 1, p. 2)
- A2: speed and memory are measured on an A100 80GB GPU with the authors' fused scan kernel
  (App. E.5, pp. 35-36)
- A3: language models are trained on the Pile with the stated recipes, at about 125M-1.3B
  parameters for scaling laws and up to 2.8B for downstream tests (Sec. 4.2, p. 11, App. E.2)
- A4: data is discrete tokens (text, DNA) where content-dependent selection helps; smooth,
  uniformly sampled signals can favour time-invariant layers (p. 17, App. E.4.1, p. 34)
- A5: synthetic tasks use 2-layer models on generated data with a 16-token vocabulary
  (Sec. 4.1.2, p. 10, App. E.1, p. 29)
- A6: DNA experiments pretrain on one human genome (HG38) with model sizes up to about 40M
  (Sec. 4.3, pp. 12-13)

## Claims

- C1: Training compute and memory are linear in sequence length, and autoregressive generation takes
  constant time per step with no cache of past elements [A1] (Sec. 1, p. 2, p. 7)
- C2: Selective copying (length 4096, 16 items among noise): swapping the time-invariant S4 layer
  for the selective one raises accuracy from 18.3 to 97.0 (no gate), 57.0 to 99.7 (H3 block) and
  56.4 to 99.8 (Mamba block); gated blocks alone only help partly [A5] (Table 1, p. 11, p. 29)
- C3: Induction heads trained at length 256: Mamba stays perfect from 64 to 2^20 = 1,048,576
  (4000x the training length); attention, H3 and Hyena baselines fail beyond about 2x (attention
  tested to 2^14 only, out of memory after) [A5] (Table 11, p. 29, pp. 10-11)
- C4: In Pile scaling laws (about 125M-1.3B) Mamba matches a strong Transformer (Transformer++:
  rotary positions, SwiGLU, improved recipe) and beats the other attention-free models,
  particularly as context grows from 2048 to 8192 [A3] (Fig. 4, p. 11)
- C5: Zero-shot, each Mamba size is best or tied in its size class on every metric; Mamba-2.8B
  averages 63.3 against 59.1 (Pythia-2.8B), 61.7 (Pythia-6.9B), 63.0 (GPT-J-6B), 62.9 (OPT-6.7B)
  and 62.5 (RWKV-7.4B) [A3] (Table 3, p. 12)
- C6: On HG38 at context 1024, Mamba matches Transformer++ and HyenaDNA perplexity with about 3-4x
  fewer parameters at the largest size (about 40M) [A4, A6] (Fig. 5, p. 13)
- C7: With tokens and compute held fixed, Mamba's DNA perplexity improves as context grows to 2^20
  while HyenaDNA's gets worse [A4, A6] (Fig. 5, p. 13)
- C8: Five-way great-ape DNA classification (chance 20%) at context 2^20: Mamba 1.4M 71.67, Mamba
  7M 81.31, HyenaDNA 1.4M 54.87; HyenaDNA 1.4M beats Mamba 1.4M at
  2^12, 2^14 and 2^16 (28.43 vs 27.50, 41.17 vs 27.66, 42.22 vs 40.72) [A4, A6] (Table 13, p. 34)
- C9: On piano audio (YouTubeMix), Mamba (complex-valued here) and the S4+MLP baseline both improve
  with context from 8192 to about 10^6 samples, and Mamba is better throughout with a widening gap
  [A1] (Fig. 7, p. 14)
- C10: On SC09 speech generation a 6.1M Mamba gets FID 0.94 against 1.99 for SaShiMi (5.8M) and
  1.42 for DiffWave+SaShiMi (23.0M); a 24.3M Mamba gets 0.67 [A1] (Table 4, p. 15)
- C11: The fused scan (N = 16) beats FlashAttention-2 beyond length 2K and is up to 20-40x faster
  than a plain PyTorch scan [A2] (Sec. 4.5, p. 15, Fig. 8, p. 15)
- C12: Inference throughput is 4-5x that of a similar-sized Transformer at prompt length 2048, since
  without a KV cache much larger batches fit; an untrained Mamba-6.9B is faster than a
  Transformer-1.3B [A1, A2] (Fig. 8, p. 15, App. E.5, p. 36)
- C13: Training memory is comparable to an optimised Transformer, slightly higher: for 125M models
  at length 2048, 4.8 vs 4.6 GB at batch 1 and 38.2 vs 34.5 GB at batch 32 [A2]
  (Table 15, p. 36)
- C14: In 350M-model ablations, replacing a time-invariant layer with the selective one improves
  perplexity from 10.24-10.34 to 8.95 (H3 block) and 10.54-10.75 to 8.69 (Mamba block); the
  time-invariant variants, real or complex, are close to each other [A3] (Table 6, p. 16)
- C15: Making parameters selective: none 10.93, B only 10.15, C only 9.98, Δ only 9.81, all three
  8.71; Δ matters most [A3] (Table 7, p. 16)
- C16: State size N helps only with selective B and C: from N = 1 to 16 perplexity goes 9.73 to 8.71
  (367.1M to 371.5M parameters), against 9.88 to 9.81 with constant B, C [A3] (Table 10, p. 17)
- C17: A wider Δ projection helps modestly: none 9.12, size 1 8.97, size 64 8.71 [A3]
  (Table 9, p. 17)
- C18: For selective SSMs on language, real initialisations A_n = -(n+1) or random (both 8.71) beat
  A_n = -1/2 (8.85) and complex S4D-Lin (9.16) [A3] (Table 8, p. 16)
- C19: Interleaving Mamba blocks with MLP blocks is only slightly worse, and with attention blocks
  only slightly better, than stacking Mamba blocks alone (left panel of the figure) [A3]
  (App. E.2.2, pp. 30-31, Fig. 9, p. 31)
- C20: On long raw audio the selective layer is significantly worse than the time-invariant S4
  layer in the same block; when only the inner U-Net layers differ, the gap mostly closes [A1]
  (App. E.4.1, pp. 34-35, Fig. 10, p. 35)

## Implementation notes

- A selective SSM can reset its state at a boundary (Δ large, or g near 1); the paper names RL
  episode boundaries as an example but doesn't test it (source: p. 9, p. 25)
- Δ bias initialised to softplus^-1 of Uniform(0.001, 0.1) (source: p. 9)
- Δ projection size R is a small fraction of D; ablations fix 64 at 350M (source: p. 9,
  Table 10, p. 17)
- Convolution width is not stated; set it from the authors' code (source: assumption)
- Long sequences that don't fit on-chip are scanned in chunks, passing the state on (source: p. 28)
- Scaling-law recipe: AdamW, clip 1.0, weight decay 0.1, no dropout, warmup and cosine decay; peak
  learning rate 5x GPT-3's, β = (0.9, 0.95), RMSNorm, no linear bias (source: App. E.2.1, p. 30)
- Code and checkpoints: github.com/state-spaces/mamba (source: p. 2); not read
- Licence of the copy read: CC BY 4.0, arXiv v2 (source: arXiv abstract page, 2026-12-05). Venue:
  COLM 2024 (source: https://colmweb.org/2024/AcceptedPapers.html, 2026-12-05)
- For game agents: the per-frame state is E·D·N numbers per block plus the convolution's buffer,
  fixed however long the episode; only the current frame is processed. What survives in that
  state is learned, not guaranteed (source: assumption, from Alg. 2, p. 6 and p. 5)

## Limitations / open questions

- Selection helps discrete data but can hurt data where time-invariant SSMs excel (p. 17).
- Only small models are evaluated (below strong open LLMs and the 7B scale of RWKV, RetNet);
  scaling may need further engineering (p. 17).
- Whether SSMs support fine-tuning, prompting, RLHF, quantisation and so on as Transformers do is
  left open (p. 17).
- Mamba and Pythia use context 2048 in Table 3, RWKV 1024 (p. 12).
- Sequence length warmup for DNA wasn't ablated (p. 33).
- The abstract says "Mamba-3B"; the model in Table 3 is 2.8B. Throughput is "5x" in the abstract
  and "4-5x" in Sec. 4.5; speed over attention "up to 7x at 32K" appears only in App. D (p. 28).
- Open question: no RL or partial-observability experiment; memory over long episodes for agents
  is untested here.

## Related

- extends [[gu2022efficiently]]: makes the SSM's parameters input-dependent and replaces the
  convolution with a scan.
- related [[vaswani2017attention]]: the attention architecture it competes with.
- related [[samsami2024mastering]]: state-space world model for memory tasks.
- related [[parisotto2020stabilizing]]: gated transformer memory for RL.
- related [[bulatov2022recurrent]]: recurrent memory around a transformer, discussed as related work.
- related [[hochreiter1997long]]: LSTM gating, which the paper relates its selection mechanism to
  (App. A).
- related [[chung2014empirical]]: cited with it for the GRU's gating (App. A).
- related [[pascanu2013difficulty]]: cited for older RNNs' vanishing gradients (App. B.3).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
