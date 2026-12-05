---
id: dehghani2022misnomer
title: The Efficiency Misnomer
authors: [Mostafa Dehghani, Anurag Arnab, Lucas Beyer, Ashish Vaswani, Yi Tay]
year: 2022
venue: ICLR 2022 (arXiv v2 read)
url: https://arxiv.org/abs/2110.12894
arxiv: 2110.12894
doi:
pdf_sha256: 1e2db241c2de5463e7f8b455994ebfb0267db0b9b28542f259d8732d9385eee6
tags: [efficiency-metrics, flops, parameter-count, latency, throughput, evaluation, vision-transformer, efficient-architecture]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# The Efficiency Misnomer

<!-- Copy read: arXiv v2, "Published as a conference paper at ICLR 2022" (16 pages: main text
pp. 1-9, references pp. 10-15, appendices A and B on p. 16). Licence: arXiv's non-exclusive
distribution licence (abstract page); the note paraphrases and copies no figures. -->

## TL;DR

Position paper with small ViT experiments: parameters, FLOPs and speed can rank models differently,
so no single cost indicator suffices. Report and plot all available ones, for a stated setup. E.g.
ViT D48 and W3072 have similar FLOPs and parameters but run at 0.64 and 0.35 ms per image (TPU).

## Problem

Papers often assume that cost indicators (parameter count, FLOPs, speed) move together and report
only some, which can give partial or unfair comparisons, and can be done selectively (Abstract,
p. 1, Sec. 1, p. 1). The paper calls this the "efficiency misnomer" (p. 1).

## Method

A discussion paper: definitions, examples from the literature, and a few measurements.

- Indicators (Sec. 2, p. 3): FLOPs or MACs, usually computed theoretically, ignoring what can run
  in parallel; trainable parameters; speed, as throughput (examples per second), latency (seconds
  per forward pass, ignoring batching parallelism: 100 examples in 1 s is 100/s but 1 s latency),
  wall-clock time, pipeline bubble, and memory access cost.
- Others (App. B, p. 16): sample efficiency, carbon footprint, money, size of activations, memory
  consumption (peak memory, or largest batch that fits a device).
- Measurements: Transformer, Universal Transformer and Switch Transformer on SuperGLUE (Mesh
  TensorFlow, 64 TPU-V3; Fig. 1, p. 2); a small ViT scaled in depth (D6-D48) or width
  (W768-W4096) on ImageNet (Scenic, 64 TPU-V3; Fig. 4, p. 6, Table 2, p. 16); DeiT, Swin, RegNet
  and EfficientNet from published accuracies, timed with timm's PyTorch code on a V100 GPU
  (Fig. 5, p. 7); ViT-B at four patch sizes (Table 1, p. 9).

## Assumptions

- A1: Speed figures hold for the stated hardware and software; speed depends on both, and on the
  implementation (Sec. 2, p. 3, Sec. 4, p. 9)
- A2: ViT depth/width runs: the width runs grow heads and FFN with the per-head size fixed, depth
  runs add encoder blocks, all other hyperparameters stay at the cited papers' defaults
  (Sec. 2.2, p. 6)
- A3: The models are Transformer or convolutional networks for image classification or SuperGLUE,
  on TPU-V3 or V100 server accelerators; no phone, CPU or embedded device is measured
  (reader's inference, Fig. 1, p. 2, Fig. 5, p. 7)
- A4: FLOPs are theoretical counts from the architecture (Sec. 2, p. 3)

## Claims

- C1: FLOPs do not necessarily translate to speed, since they miss sequential dependencies
  (parallelism) and memory access costs; throughput and peak memory reflect real use better but
  depend strongly on hardware and implementation [A1, A4] (Sec. 1, p. 1, Sec. 2, p. 3)
- C2: Parameter sharing lowers the parameter count while FLOPs or speed stay the same; the
  Universal Transformer stays near the vanilla Transformer's quality-parameters frontier but needs
  more computation at similar parameter capacity [A1, A3, A4] (Sec. 2.2, p. 5, Fig. 1, p. 2)
- C3: The Switch Transformer (mixture of experts) falls short of the vanilla Transformer in quality
  against parameters but trades off much better against FLOPs and speed: the ranking reverses with
  the indicator [A1, A3] (Sec. 2.2, p. 5, Fig. 1, p. 2)
- C4: Parameter sharing can save inference memory without a significant saving in training memory,
  since the activations kept for the backward pass are as large as without sharing [A3]
  (Sec. 2.1, p. 4)
- C5: Sparsity (structured or unstructured) can cut theoretical FLOPs, often by orders of magnitude,
  without equal speed-ups: routing overhead and poor batching for mixture of experts, and on current
  hardware, where memory access costs far more than compute, low-level sparse ops not matching
  dense efficiency [A4] (Sec. 2.2, p. 6)
- C6: Scaling a small ViT, by FLOPs or parameters width wins at small budgets and depth at larger
  ones; by speed (msec/image) this need not hold, because wider models have fewer sequential and
  more parallelizable operations [A1, A2, A3] (Sec. 2.2, p. 6, Fig. 4, p. 6)
- C7: D48 and W3072 have similar cost in FLOPs and parameters (93.42M, 4.43 GFLOPs, 61.8% against
  101.52M, 4.44 GFLOPs, 58.3%), suggesting D48 is Pareto-better, but they run at 0.64 and 0.35
  msec/image, so W3072 is not necessarily worse [A1, A2, A3] (Sec. 2.2, p. 6, Table 2, p. 16)
- C8: The measured rows (parameters M / GFLOPs / msec per image / ImageNet top-1 %) are:
  D6 18.89/0.61/0.09/37.5; D8 22.44/0.79/0.11/42.4; D16 36.63/1.52/0.22/51.5;
  D24 50.83/2.25/0.32/55.7; D32 65.03/2.98/0.43/58.8; D48 93.42/4.43/0.64/61.8;
  W768 9.47/0.31/0.11/34.4; W1024 24.81/0.92/0.16/45.2; W1536 42.51/1.70/0.22/50.3;
  W3072 101.52/4.44/0.35/58.3; W4096 173.10/7.80/0.68/63.3 [A1, A2, A3] (Table 2, App. A, p. 16)
- C9: Across families on ImageNet, EfficientNet is on the accuracy-parameters and accuracy-FLOPs
  Pareto frontiers, while Swin Transformer dominates accuracy against msec/example (V100), so no
  family is clearly the most efficient [A1, A3] (Sec. 3.1, p. 7, Fig. 5a)
- C10: At similar FLOPs, EfficientNet has fewer parameters than other families such as RegNet and
  Swin, but is slower (more msec/example) than RegNet and Swin [A1, A3] (Sec. 3.1, p. 7, Fig. 5b)
- C11: Within one model family most indicators correlate, so one may suffice (not always: depth
  against width scaling differs); across different architectures one indicator is not enough [A3]
  (Sec. 3.1, p. 7, footnote 3)
- C12: Some transformer variants have the same parameter count but very different GFLOPs, speed and
  accuracy, because input resolution (224 to 384) changes the token count [A1, A3]
  (Sec. 3.1, p. 7, p. 8, Fig. 5)
- C13: Matching parameters is unfair to or misleading for token-free models (up-scaling the
  Transformer stack to replace embedding parameters slows the model substantially, as ByT5 does),
  sparse models and ViTs of varying patch size [] (Sec. 3.2.1, p. 8)
- C14: An encoder-decoder with L + L layers has about the parameters of a 2L-layer decoder-only
  model, but half the compute and twice the speed (attributed to Raffel et al.) [] (Sec. 3.2.1, p. 8)
- C15: ViT-B at 224×224 with patch 8/16/32/64 has 86.5/86.6/88.2/95.3M parameters but
  78.54/17.63/4.42/0.93 GFLOPs and 7.17/1.30/0.39/0.11 msec/example (64 TPU-V3): parameters rise
  as FLOPs and time fall [A1, A3] (Table 1, Sec. 3.2.1, p. 9)
- C16: Compute-matched comparisons can also be unfair: shrinking a baseline to match a method whose
  saving doesn't touch parameters starves its capacity (Perceiver IO's baseline BERT: 20M parameters
  against 425M, and 6 layers against 40), and that baseline would be substantially faster if speed
  were matched instead; with no fair match, show several [] (Sec. 3.2.2, p. 9)
- C17: Architecture search should choose its cost indicator with care: treating indicators as
  interchangeable risks a large search that finds impractical models [] (Sec. 3.3, p. 9)
- C18: Recommendation: using any single indicator can mislead, parameter count being the most
  problematic; report and plot curves for all available indicators, and, since measuring every
  indicator on all hardware is impractical, limit efficiency claims to the exact setup evaluated
  [] (Sec. 4, p. 9)
- C19: Training time as an indicator can be gamed: a short schedule or a lower weight decay reaches
  moderate quality sooner but plateaus lower (ResNet-101x3 on JFT-300M, curves from Kolesnikov et
  al.), so "A reaches X faster than B" says nothing about another model or target quality [A1]
  (Sec. 2.1, p. 4, p. 5, Fig. 2, Fig. 3)
- C20: Hardware and compiler details change cost: weight decomposition cuts FLOPs 75% yet can be
  slower on GPUs, whose library favours 3×3 convolutions; TPU-V3 pads sequence length to a multiple
  of 128, so a ViT class token can cost up to 50% memory overhead against global average pooling
  (both reported from cited work) [A1] (Sec. 2.2, p. 6)
- C21: Dollár et al. argue that activation count (elements in the building blocks' output tensors)
  is a reliable runtime predictor, and showed that on memory-bandwidth-limited hardware, it
  correlates with runtime more strongly than FLOPs do (reported from cited work) [A1]
  (App. B, p. 16)

## Implementation notes

- The paper gives no batch size, numeric precision or timing procedure for any msec figure, so
  "msec/example" may be amortised batch throughput rather than single-input latency (source:
  assumption)
- Accuracies and costs in Fig. 5 come from Steiner et al. and Liu et al.; only the figure gives
  them, no table (source: Fig. 5, p. 7)
- Fig. 1 has no table either (source: Fig. 1, p. 2)
- ViT patch embedding parameters are patch×patch×3×embedding size, 64×64×3×768 for B/64
  (source: footnote 4, p. 9)

## Limitations / open questions

- The paper says holistic reporting on all hardware is impractical and proposes no single
  replacement metric; comparing capacity across architectures is left open (Sec. 4, p. 9).
- Table 1 gives ViT-B/64 a sequence length of 17, but the caption's formula (224/64)² + 1 gives
  13.25; 17 corresponds to a 4×4 grid, i.e. padding or a 256-pixel extent (reader's arithmetic;
  the paper doesn't say) (Table 1, p. 9).
- The text says W3072 splits its QKV dimension 768 across 8 heads; Table 2 says 12 heads
  (p. 6, p. 16).
- Open question: all measurements are on server accelerators; whether the same disagreements, and
  which indicator, matter on a phone CPU, GPU or NPU at batch 1 is not tested here.
- Open question (reader's observation): in Fig. 5a RegNet and EfficientNet are close to Swin in
  parts of the speed plot, so "Swin dominates" is the paper's reading of a log-scale figure (p. 7).

## Related

- related [[tan2019efficientnet]]: its FLOPs-optimised family leads on parameters and FLOPs but not
  on speed (C9, C10).
- related [[tan2019mnasnet]]: cited as search with measured latency as the cost indicator.
- related [[wu2019fbnet]]: cited with MnasNet for latency-based search.
- related [[ma2018shufflenet]]: cited for memory access cost as an indicator and bottleneck.
- related [[vaswani2017attention]]: the vanilla Transformer baseline of Fig. 1.
- related [[krizhevsky2012imagenet]]: cited among vision work using parameter count.
- related [[he2016deep]]: cited among work using FLOPs as the efficiency measure.
- related [[howard2017mobilenets]]: separable convolutions as an example of structured sparsity.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
