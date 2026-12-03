---
id: huang2025self
title: "Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion"
authors: [Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman]
year: 2025
venue: NeurIPS 2025 conference paper (arXiv v2 read)
url: https://arxiv.org/abs/2506.08009
arxiv: 2506.08009
doi:
pdf_sha256: 4374996e5afedccea389065da9371662f7ba04ec8e635aa4eacb3e1781043169
tags: [video-generation, self-forcing, autoregressive, diffusion, distillation, kv-cache, exposure-bias, real-time, world-model]
area: world-models
area2:
status: read
read: 2026-12-03
---

# Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion

## TL;DR

Self Forcing post-trains a causal 4-step video diffusion model on its own KV-cached rollouts with a
video-level distribution-matching loss and truncated gradients; from Wan2.1-1.3B it streams 832×480
at 17 FPS, 0.69 s latency on one H100, with VBench total 84.31 (many-step Wan2.1: 84.26).

## Problem

Autoregressive (AR) video diffusion trained by Teacher Forcing (TF, clean ground-truth context) or
Diffusion Forcing (DF, noisy ground-truth context) must at inference condition on its own imperfect
frames; this exposure bias accumulates error and degrades quality over time (Sec. 1, pp. 1-2).
Adding noise to context at inference costs temporal consistency, KV-cache simplicity and latency
without solving it (p. 2). CausVid also uses distribution matching, but on DF outputs, which are
not the distribution the model produces at inference (Sec. 2, p. 3).

## Method

Version read: arXiv v2 (10 Nov 2025; v1 9 Jun 2025), under CC BY-NC-SA 4.0 per its abstract page;
NeurIPS 2025 (footer p. 1; "spotlight" per the arXiv comment). Adobe Research and UT Austin.

- **AR diffusion:** p(x^1:N) = product of p(x^i | x^<i), each conditional a diffusion model; "frame"
  also stands for a chunk. DiT with causal attention over causal-3D-VAE latents, text-conditioned.
  TF/DF train all frames in parallel with attention masks (Sec. 3.1, Fig. 2, pp. 3-4).
- **Self-rollout (Alg. 1):** training generates frame by frame as inference does, from a KV cache of
  its own clean outputs. Each frame starts from noise; each step predicts a clean frame and re-noises
  it to the next lower level (Sec. 3.2, pp. 4-5).
- **Gradient truncation:** one step s ~ Uniform(1..T) per sample sequence and iteration; every frame
  is denoised from step T down to s, step s's output is the frame, and only that call has gradients.
  No gradient flows into the KV cache from later frames (Sec. 3.2, Alg. 1, p. 5).
- **Video-level loss:** noise generated and real videos and match the two noisy distributions over
  the whole sequence, by DMD (reverse KL, score difference), SiD (Fisher divergence) or a GAN
  (approximately Jensen-Shannon) (Sec. 3.3, pp. 5-6). TF/DF are read as frame-wise matching with
  data-distribution context (p. 6).
- **DMD loss:** 0.5·||x̂ − sg[x̂ − (f_ψ(x̂_t,t) − f_φ(x̂_t,t))]||², f_φ the pretrained "real
  score" network, f_ψ a critic trained by diffusion loss on generated samples (Eq. 2-3, pp. 16-17).
  SiD uses α = 1 (Eq. 4, p. 17). GAN: relativistic loss with finite-difference R1+R2, λ = 30,
  σ = 0.05, extra cross-attention and classification heads on the critic, t sampled in
  [t_(s−1), t_s] (Eq. 5-7, p. 17).
- **Rolling KV cache (Alg. 2):** keep KV of the most recent L frames, evict the oldest; O(TL) per
  new frame against O(TL²) for a bidirectional sliding window and O(L² + TL) for a causal one that
  recomputes KV (Sec. 3.4, Fig. 3, pp. 6-7). The first latent encodes one image without temporal
  compression, so in training the last chunk is blocked from attending to the first chunk
  (p. 6, App. B, p. 17).
- **Setup:** Wan2.1-T2V-1.3B (flow matching; 5 s, 16 FPS, 832×480). First finetuned with causal
  masking on 16k ODE solution pairs from the base model (CausVid's initialization). 4 steps at
  t = 1000, 750, 500, 250 with timestep shift k = 5; frame-wise and chunk-wise (3 latent frames)
  variants (Sec. 4, App. A, p. 7, p. 16).
- **Data:** about 250k filtered, LLM-expanded VidProM prompts; DMD and SiD use no video training
  data; 70k videos from the 14B model train the GAN and fine-tune the many-step TF/DF baselines
  (Sec. 4, App. A, p. 7, p. 16).
- **Training:** mostly 64 GPUs (80 GB), batch 1 per GPU with gradient accumulation; learning rate
  2e-6 for the generator (critic 4e-7 for DMD, 2e-6 else), EMA 0.99, β1 = 0. DMD / SiD / GAN: real
  score 14B / 1.3B / none (CFG 3.0 for the first two), batch 64 / 64 / 768, generator:critic update
  ratio as printed 5 / 5 / 1; critic starts from Wan 1.3B (App. A, Table 3, pp. 16-17).
- **Evaluation:** VBench (rewritten prompts) and a side-by-side preference study on 1003
  MovieGenBench prompts, one user per prompt; speed on one H100 (Sec. 4, App. A, App. E, p. 7,
  p. 16, p. 19).

## Assumptions

- A1: a strong pretrained bidirectional text-to-video diffusion model (Wan2.1-1.3B) is the starting point, first converted by causal-mask finetuning on its ODE pairs (Sec. 4, p. 7)
- A2: Self Forcing is a post-training stage that needs relatively few gradient updates (Sec. 1, p. 2)
- A3: the generator is a few-step (4-step) diffusion model (Sec. 3.2, Sec. 4, p. 4, p. 7)
- A4: pretrained diffusion weights give the real score and critic networks (DMD, SiD), or a critic plus videos from a larger model (GAN) (App. A, Table 3, pp. 16-17)
- A5: the task is short text-to-video: 5 s at 16 FPS, 832×480, causal-VAE latents (Sec. 3.1, Sec. 4, p. 4, p. 7)
- A6: quality means VBench scores on rewritten prompts or users' side-by-side preference (Sec. 4, App. A, App. E, p. 7, p. 16, p. 19)
- A7: speed is measured on one NVIDIA H100 (Sec. 4, p. 7)
- A8: training has about 64 GPUs (Sec. 4, App. A, p. 9, p. 16)

## Claims

- C1: Chunk-wise Self Forcing (DMD, 1.3B, 832×480) generates at 17.0 FPS with 0.69 s first-frame
  latency; the frame-wise variant has 0.45 s latency, the lowest listed, at 8.9 FPS
  [A1, A3, A5, A7] (Table 1, pp. 7-8)
- C2: Chunk-wise VBench total / quality / semantic is 84.31 / 85.07 / 81.28 against Wan2.1's
  84.26 / 85.30 / 80.09 (0.78 FPS, 103 s latency), SkyReels-V2 82.67 / 84.70 / 74.53, MAGI-1
  79.18 / 82.04 / 67.74, CausVid 81.20 / 84.05 / 69.80 (also 17.0 FPS, 0.69 s) and LTX-Video
  80.00 / 82.30 / 70.79: highest total and semantic in the table, not highest quality
  [A1, A3, A5, A6] (Table 1, p. 8)
- C3: Frame-wise Self Forcing scores 84.26 / 85.25 / 80.30, against NOVA 80.12 / 80.39 / 79.05 and
  Pyramid Flow 81.72 / 84.74 / 69.62 [A1, A3, A5, A6] (Table 1, p. 8)
- C4: The paper states its visual quality is slightly better than Wan2.1's and SkyReels-V2's at
  about 150× lower latency [A1, A3, A5, A6, A7] (Sec. 4, Fig. 5, p. 8)
- C5: Users prefer chunk-wise Self Forcing over CausVid in 66.1% of comparisons, Wan2.1 62.7%,
  SkyReels-V2 57.9%, MAGI-1 54.2% [A1, A3, A5, A6] (Fig. 4, App. E, p. 7, p. 19)
- C6: Chunk-wise, under the same setup, VBench totals are DMD 84.31, SiD 84.07, GAN 83.88, above
  many-step (50×2) DF 82.95 and TF 83.58 and 4-step DF+DMD 82.76 and TF+DMD 82.32; quality scores
  (85.07, 85.52, 85.06) also beat all four baselines (at most 84.34)
  [A1, A3, A4, A5, A6] (Table 2, Sec. 4, p. 9)
- C7: Frame-wise, totals are DMD 84.26, SiD 83.54, GAN 83.27 against DF 77.24, TF 80.34, DF+DMD
  80.56, TF+DMD 78.12 [A1, A3, A4, A5, A6] (Table 2, p. 9)
- C8: Going from chunk-wise to frame-wise (more AR steps) degrades the TF/DF baselines, usually as
  growing over-saturation or over-sharpening (totals fall 2.20 to 5.71 points), while Self Forcing
  holds (DMD 84.31 → 84.26) [A1, A3, A4, A5, A6] (Table 2, Sec. 4, p. 9)
- C9: CausVid's saturation increases over the video from error accumulation (qualitative)
  [A5] (Fig. 5, Sec. 4, p. 8)
- C10: Per iteration, Self Forcing's training time is comparable to TF and DF (DMD, chunk-wise).
  Read off the figure: generator update about 12.2-14.6 s for 1-4 steps vs 14.2 (DF) and 18.3
  (TF); critic update about 4.7-7.0 s vs 5.0 and 5.9 [A1, A3, A5, A8] (Fig. 6, Sec. 4, pp. 9-10)
- C11: At equal wall-clock training time Self Forcing reaches higher VBench total than TF and DF
  (plotted to about 32 min; about 0.840 vs peaks of about 0.828 DF and 0.825 TF, read off the
  figure) [A1, A3, A5, A6, A8] (Fig. 6, Sec. 4, pp. 9-10)
- C12: The authors attribute that efficiency to processing each frame's or chunk's tokens in
  parallel and to using full attention (FlashAttention-3) without the causal masks TF/DF need
  [A3] (Sec. 4, p. 9)
- C13: Each DMD run converges in about 1.5 h on 64 H100s; SiD and GAN take 2-3 h
  [A1, A2, A3, A4, A5, A8] (Sec. 4, App. A, p. 9, p. 16)
- C14: For 10 s videos, recomputing the KV cache at each window shift gives 4.6 FPS; the rolling
  cache with first-chunk-blind training keeps 16.1 FPS [A1, A3, A5, A7] (Sec. 4, p. 9)
- C15: A naive rolling KV cache (every chunk attends to the first chunk in training) causes severe
  artifacts beyond the training length; blocking the last chunk from the first chunk mitigates
  them (qualitative, four examples) [A1, A3, A5] (Sec. 3.4, App. B, Fig. 7, p. 6, pp. 17-18)
- C16: Error accumulation is mitigated within the training context length, but quality still
  degrades in videos substantially longer than those seen in training
  [A1, A3, A5] (Sec. 5, p. 10)
- C17: On the 16 VBench dimensions, Self Forcing generally leads on semantic alignment; the
  frame-wise variant shows more motion (dynamic degree) but worse background consistency, motion
  smoothness and flickering than chunk-wise [A1, A3, A5, A6] (Fig. 8, App. C, p. 18)

## Implementation notes

- The paper gives a project page (self-forcing.github.io) and says it builds on the Wan2.1 and CausVid code; it states no code URL of its own, and none was checked (source: Abstract, App. A, p. 16)
- Latent frames per training clip and the rolling cache size L are not stated (source: this paper)
- A 5 s clip is probably 81 frames, 21 latent frames, 7 chunks of 3 (source: assumption, from Wan2.1's usual setup)
- The 16k ODE-pair initialization is only named; its protocol is CausVid's (source: Sec. 4, p. 7)
- The training loop draws a single s per sequence, shared by all its frames (source: Alg. 1, p. 5)
- Each frame's cache entry is computed from the clean output at timestep 0, an extra forward pass without gradients (source: Alg. 1, p. 5)
- Data prediction is G(x,t,c) = c_skip·ε − c_out·v(c_in·x_t, c_noise(t'), c) with c_skip = c_in = c_out = 1, as printed (source: Eq. 1, p. 16)
- The printed c_skip·ε in Eq. 1 is probably meant to be c_skip·x_t, giving the usual flow-matching data prediction (source: assumption, from Eq. 1)
- Forward process: printed as x_t = (t'/1000)·x + ((1−t')/1000)·ε, which can't be meant since sampling starts from pure noise at t = 1000; presumably x_t = (1 − t'/1000)·x + (t'/1000)·ε (source: assumption, from App. A)
- Whether "generator/critic update ratio 5" means five critic updates per generator update (usual in DMD2) is not spelled out (source: assumption)
- The DMD gradient normalisation used by DMD implementations does not appear in Eq. 3; check the authors' code before relying on the plain form (source: assumption)

## Limitations / open questions

- Quality degrades well past the training length; gradient truncation may limit learning long-range dependencies. The authors suggest better extrapolation and recurrent (state-space) models (Sec. 5, p. 10)
- Possible misuse: real-time generation removes a cost barrier to deepfakes (App. D, pp. 18-19)
- The text says Self Forcing outperforms all baselines consistently, but on semantic score chunk-wise SiD (78.24) and GAN (79.16) are below all four baselines (79.85-80.67), and frame-wise GAN (78.08) is below DF+DMD (78.71) (Table 2, p. 9)
- The text says chunk-wise has the highest VBench scores of all compared models, but Wan2.1 (85.30) and frame-wise Self Forcing (85.25) beat its quality score 85.07, and its total leads Wan2.1 by only 0.05 (Table 1, pp. 7-8)
- Reader: the frame-wise variant's 8.9 FPS is below the 16 FPS playback rate, so by the paper's own definition of real time only chunk-wise qualifies (Sec. 4, Table 1, pp. 7-8)
- Reader: the user study has one rater per prompt and reports no intervals or significance; it has no frame-wise arm (Fig. 4, App. E, p. 7, p. 19)
- Reader: no seeds or error bars on VBench; rolling-cache quality is shown only qualitatively, with no score against length
- Reader: "data-free" for DMD/SiD still needs the pretrained models, prompts and ODE pairs from the base model
- Open question: how much of the gain is the video-level loss and how much the self-rollout? TF/DF+DMD swap the training-time context and keep the loss; no arm keeps self-rollout with a frame-wise loss
- Open question: a rolling window forgets whatever leaves it; nothing tests revisits or object permanence
- Open question: text-only conditioning; nothing tests actions or interactive control

## Related

- related [[shin2026remember]]: M2R's fourth training stage is "Self Forcing" (2,000 iterations, after
  teacher forcing and causal consistency distillation, not this paper's ODE initialization), and its
  memory distillation again uses DMD, plus an L2 match; it samples 2 steps (compare
  [[shin2026remember#C22]]) and keeps one chunk plus the initial chunk as attention sink, where this
  paper trains the last chunk not to see the first. Its surface memory addresses what a rolling
  window forgets ([[shin2026remember#C2]]); revisit rollouts and the distillation loss are in
  [[shin2026remember#C19]]
- related [[bruce2024genie]]: cited among autoregressive video models; Genie reports about 1 FPS and
  16 frames of memory ([[bruce2024genie#C8]])
- related [[alonso2024diffusion]]: not cited; another few-step AR diffusion world model, where
  compounding error depends on the diffusion parameterisation ([[alonso2024diffusion#C4]])
- related [[hafner2025scalable]]: not cited; its shortcut forcing is Diffusion Forcing plus shortcut
  models (its Method), and 4-step sampling nears 64-step Diffusion Forcing
  ([[hafner2025scalable#C18]]), a few-step route that keeps DF-style training-time context

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
