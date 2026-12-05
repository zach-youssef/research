---
id: tan2019efficientnet
title: "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"
authors: [Mingxing Tan, Quoc V. Le]
year: 2019
venue: ICML 2019 (arXiv v5 read)
url: https://arxiv.org/abs/1905.11946
arxiv: 1905.11946
doi:
pdf_sha256: af6b1bd620f81bfaea81edf8227484588e1fcc2427d6b5020fa17454d7566c70
tags: [convolutional-network, efficientnet, compound-scaling, inverted-residual, neural-architecture-search, efficient-architecture, image-classification, transfer-learning, latency]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks

<!-- Copy read: arXiv v5 (11 pages: main text and appendix pp. 1-9, references pp. 9-11).
Licence: arXiv's non-exclusive distribution licence (abstract page); the note paraphrases and
copies no figures. -->

## TL;DR

Compound scaling grows depth, width and resolution together by fixed ratios, and beats growing one
alone. Applied to a searched baseline (B0: 77.1% ImageNet top-1, 5.3M parameters, 0.39B FLOPS) it
gives B1-B7, up to 84.3% at 66M and 37B. Latency is measured only on a server CPU.

## Problem

ConvNets are usually scaled up in one of depth, width or input resolution; scaling two or three by
hand is tedious and usually sub-optimal (Sec. 1, p. 1, Sec. 2, p. 3).

## Method

- A network is stages `i`, each repeating operator `F_i` `L_i` times on `H_i×W_i×C_i` tensors.
  Scaling keeps the operators and multiplies depth `L_i` by `d`, width `C_i` by `w` and resolution
  by `r`, to maximise accuracy under memory and FLOPS limits (Eq. 1-2, Sec. 3.1, p. 3).
- A regular convolution's FLOPS grow as `d`, `w²`, `r²`: doubling depth doubles them, doubling
  width or resolution quadruples them (Sec. 3.3, p. 5).
- Compound scaling with one user coefficient `φ`: `d = α^φ`, `w = β^φ`, `r = γ^φ`, with
  `α·β²·γ² ≈ 2` and `α, β, γ ≥ 1`, so FLOPS grow by about `2^φ` (Eq. 3, Sec. 3.3, p. 5).
- Step 1: fix `φ = 1` and grid-search `α, β, γ` on the small baseline; for B0 they are 1.2, 1.1,
  1.15. Step 2: keep them and raise `φ` to get B1-B7 (Sec. 4, p. 5).
- Baseline B0 from multi-objective architecture search over MnasNet's space, objective
  `ACC(m)·[FLOPS(m)/T]^w` with `w = -0.07` and target `T` = 400M FLOPS. FLOPS, not latency, since
  no device is targeted (Sec. 4, p. 5).
- B0 (Table 1, p. 5), as operator, input resolution, channels, layers: 3×3 conv, 224, 32, 1;
  MBConv1 k3, 112, 16, 1; MBConv6 k3, 112, 24, 2; MBConv6 k5, 56, 40, 2; MBConv6 k3, 28, 80, 3;
  MBConv6 k5, 14, 112, 3; MBConv6 k5, 14, 192, 4; MBConv6 k3, 7, 320, 1; 1×1 conv, pooling and FC,
  7, 1280, 1. MBConv is MobileNetV2's inverted bottleneck ([[sandler2018mobilenetv2]]), here with
  squeeze-and-excitation added (Sec. 4, p. 5).
- Training: RMSProp (decay 0.9, momentum 0.9), batchnorm momentum 0.99, weight decay 1e-5, learning
  rate 0.256 decayed by 0.97 every 2.4 epochs, SiLU (Swish-1), AutoAugment, stochastic depth with
  survival 0.8, dropout rising linearly from 0.2 (B0) to 0.5 (B7), early stopping on 25K images
  held out from training (Sec. 5.2, p. 6, p. 7).

## Assumptions

- A1: The networks are ConvNets scaled uniformly across stages with fixed operators (Sec. 3.1,
  p. 3)
- A2: Convolutions dominate the compute cost (Sec. 3.3, p. 5)
- A3: Accuracy is ImageNet single-crop, single-model accuracy after supervised training from
  scratch (reader's inference, Fig. 1, p. 1, Sec. 5.2, p. 6)
- A4: The baseline is small and the extra budget goes into a larger model, scaling up (reader's
  inference, Sec. 3.3, p. 5)
- A5: Latency is batch size 1 on a single core of an Intel Xeon E5-2690 CPU (Table 4, p. 6)
- A6: Transfer results fine-tune ImageNet-pretrained checkpoints on the target dataset (Sec. 5.3,
  p. 8)

## Claims

- C1: Scaling any one of depth, width or resolution improves accuracy, with diminishing returns for
  bigger models; each curve flattens at about 80% ImageNet top-1 [A1, A3, A4]
  (Sec. 3.2, p. 4, Fig. 3, p. 4)
- C2: The dimensions are not independent: width scaling reaches much better accuracy at equal FLOPS
  when the network is also deeper and higher-resolution, so balancing all three is critical
  [A1, A3, A4] (Sec. 3.3, p. 4, Fig. 4, p. 4)
- C3: Raising `φ` under `α·β²·γ² ≈ 2` raises total FLOPS by about `2^φ` [A1, A2] (Sec. 3.3, p. 5)
- C4: Coefficients searched once on the small baseline can be reused for all larger models;
  searching them around a large model could do better still but costs too much [A1, A4]
  (Sec. 4, p. 5)
- C5: MobileNetV1 on ImageNet, FLOPS / top-1: baseline 0.6B / 70.6; width ×2 2.2B / 74.2;
  resolution ×2 2.2B / 72.7; compound (d=1.4, w=1.2, r=1.3) 2.3B / 75.6 [A3, A4] (Table 3, p. 6)
- C6: MobileNetV2: baseline 0.3B / 72.0; depth ×4 1.2B / 76.8; width ×2 1.1B / 76.4; resolution ×2
  1.2B / 74.8; compound 1.3B / 77.4 [A3, A4] (Table 3, p. 6)
- C7: ResNet-50: baseline 4.1B / 76.0; depth ×4 16.2B / 78.1; width ×2 14.7B / 77.7; resolution ×2
  16.4B / 77.5; compound 16.7B / 78.8 [A3, A4] (Table 3, p. 6)
- C8: On B0, compound scaling (d=1.4, w=1.2, r=1.3: 1.8B, 81.1%) beats depth ×4 (1.8B, 79.0%), width
  ×2 (1.8B, 78.9%) and resolution ×2 (1.9B, 79.1%), by up to 2.5% along the curves [A3, A4]
  (Table 7, p. 8, Fig. 8, p. 8, Sec. 6, p. 8)
- C9: The effect of model scaling depends heavily on the baseline network [A1] (Sec. 1, p. 2)
- C10: ImageNet top-1 / parameters / FLOPS: B0 77.1 / 5.3M / 0.39B; B1 79.1 / 7.8M / 0.70B; B2 80.1 /
  9.2M / 1.0B; B3 81.6 / 12M / 1.8B; B4 82.9 / 19M / 4.2B; B5 83.6 / 30M / 9.9B; B6 84.0 / 43M /
  19B; B7 84.3 / 66M / 37B [A3] (Table 2, p. 6)
- C11: At similar accuracy EfficientNets use an order of magnitude fewer parameters and FLOPS than
  earlier ConvNets, e.g. B0 against ResNet-50 (76.0%): 4.9 times fewer parameters and 11 times
  fewer FLOPS; B3 is more accurate than ResNeXt-101 with 18 times fewer FLOPS; B7 matches GPipe's
  84.3% with 8.4 times fewer parameters [A3] (Table 2, p. 6, Sec. 5.2, p. 7)
- C12: CPU latency, mean of 20 runs: EfficientNet-B1 0.098 s against ResNet-152 0.554 s (5.7 times
  faster), B7 3.1 s against GPipe 19.0 s (6.1 times faster) [A3, A5]
  (Table 4, p. 6, Sec. 5.2, p. 7)
- C13: Against the best public models on 8 transfer datasets, EfficientNets use 4.7 times fewer
  parameters on geometric mean (up to 21 times) and are more accurate [A6]
  (Sec. 5.3, p. 8, Table 5, p. 7)
- C14: Against the best reported results (GPipe, DAT), they surpass 5 of 8 datasets with 9.6 times
  fewer parameters [A6] (Sec. 5.3, p. 8, Table 5, p. 7)
- C15: ImageNet test accuracy is very close to validation accuracy, e.g. B0 77.11 val / 77.23 test
  top-1, B7 84.26 / 84.33 [A3] (Table 8, p. 9)
- C16: Class activation maps suggest the compound-scaled model attends to more relevant regions with
  more object detail than single-dimension scaled ones (qualitative, random validation images)
  [A3] (Fig. 7, p. 8, Sec. 6, p. 8)

## Implementation notes

- Cost formula in the reader's terms: since convolution FLOPS go as `d·w²·r²`, one step of `φ` is
  `1.2 · 1.1² · 1.15² ≈ 1.92` times the FLOPS (source: assumption, arithmetic on Eq. 3, p. 5)
- "FLOPS" here counts multiply-adds: Table 3's 0.6B and 0.3B for MobileNetV1 and V2 are the
  mult-add counts of [[howard2017mobilenets#C2]] and [[sandler2018mobilenetv2#C6]] (source:
  assumption)
- Per-model input resolution, channel and layer rounding rules, batch size and epoch count are not
  given (source: Sec. 4, p. 5, Sec. 5.2, p. 6)
- d=1.4, w=1.2, r=1.3 in Table 3 and Table 7 matches `φ = 2` rounded (source: assumption)
- The framework, numeric precision and input resolution of each timed model are not stated, so B1's
  0.098 s is not known to be a 224×224 time (source: Table 4, p. 6, Sec. 5.2, p. 7)
- Transfer training settings follow Kornblith et al. 2019 and GPipe (source: Sec. 5.3, p. 8)
- Official code: github.com/tensorflow/tpu, `models/official/efficientnet`, not read here
  (source: Abstract, p. 1)

## Limitations / open questions

- FLOPS and parameters are the search target; no phone or accelerator latency is measured (Sec. 4,
  p. 5, Table 4, p. 6).
- The 5 of 8 in C14 includes two ties at one decimal (FGVC Aircraft 92.9 against 92.9, Food-101
  93.0 against 93.0); strictly higher on 3 (CIFAR-100, Birdsnap, Flowers) (Table 5, p. 7).
- C13's "more accurate" does not hold row by row: FGVC Aircraft is 90.7 against 90.9 and Flowers
  ties at 98.5. The Oxford Pets ratio prints 5.6x for 58M against 17M, about 3.4 (Table 5, p. 7).
- Table 4 gives B1 78.8% and B7 84.4%; Table 2 gives 79.1% and 84.3% (p. 6).
- The introduction compares B4 83.0% with ResNet-50 76.3%; Table 2 has 82.9% and 76.0% (p. 2, p. 6).
- Table 2's caption says up to 16 times FLOPS reduction; its rows reach 19 (PolyNet against B3)
  (p. 6).
- Sec. 3.3 describes Fig. 4's deeper, sharper setting as r=2.0; the figure and caption say r=1.3
  (p. 4).
- Fig. 3 and Fig. 8 start from about 76.1% where B0 is given as 77.1% (Table 2) and 77.3%
  (Table 7); the training setting of the scaling studies is not said (reader's observation, p. 4,
  p. 6, p. 8).
- The gains mix architecture, scaling and training settings customised for EfficientNet
  (Sec. 5.2, p. 7); C8 isolates scaling.
- Only scaling up is studied. Open question: do the same ratios hold when shrinking below B0, the
  direction a 60 Hz phone player needs?

## Related

- uses [[sandler2018mobilenetv2]]: the MBConv block of B0, and a baseline for C6.
- uses [[howard2017mobilenets]]: a baseline for C5; its width and resolution multipliers are two of
  the three scaled dimensions.
- uses [[he2016deep]]: ResNet-50 is a scaled baseline (C7) and comparison.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
