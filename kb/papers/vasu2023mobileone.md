---
id: vasu2023mobileone
title: "MobileOne: An Improved One millisecond Mobile Backbone"
authors: [Pavan Kumar Anasosalu Vasu, James Gabriel, Jeff Zhu, Oncel Tuzel, Anurag Ranjan]
year: 2023
venue: CVPR 2023
url: https://arxiv.org/abs/2206.04040
arxiv: 2206.04040
doi:
pdf_sha256: 29c39324d4bfade3c648c217fb99eed5c15240d4e6084ed0731f8404ce7d41bb
tags: [reparameterization, mobile-latency, npu, flops, efficient-architecture, image-classification, object-detection, semantic-segmentation, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# MobileOne: An Improved One millisecond Mobile Backbone

<!-- Copy read: arXiv v2 (16 pages, appendices A-F on pp. 11-16). Licence: arXiv's non-exclusive
distribution licence (abstract page); the note paraphrases and copies no figures. -->

## TL;DR

On an iPhone 12, latency correlates moderately with FLOPs (Spearman 0.47) and weakly with parameter
count (0.30). A branch-free depthwise-separable net, trained with extra branches that are then folded
away, reaches 75.9% ImageNet top-1 at 0.89 ms (S1) and 79.4% at 1.86 ms (S4).

## Problem

Mobile backbones are optimised for FLOPs or parameter count, which ignore memory access cost and
parallelism, so they may not track on-device latency. Small models are also hard to optimise
(Sec. 1, p. 1, p. 2).

## Method

- Latency study: PyTorch models → ONNX → Core ML packages, timed by an iOS app on an iPhone 12
  (Sec. 3.1, p. 3).
- Block: MobileNetV1's 3×3 depthwise then 1×1 pointwise. At training each has `k` copies of the
  conv+BN branch plus a BN-only skip, and the depthwise one also a 1×1 depthwise branch; `k` is
  1 to 5. At inference each is one conv + BN + activation, with no branches (Sec. 3.3, p. 4,
  Fig. 3, p. 5).
- Folding: each branch's BN goes into its conv (`W = W'·γ/σ`, `b = (b' − μ)·γ/σ + β`), a skip
  becomes an identity 1×1 kernel zero-padded to K×K, and the branches' weights and biases are
  summed (Sec. 3.3, p. 4, p. 5).
- Variants S0-S4: stages of 1, 2, 8, 5, 5, 1 blocks, scaled by width `α` and `k`; ReLU everywhere
  except SE-ReLU in S4's last two block stages; input resolution is not scaled up (Table 7, p. 6,
  Sec. 3.3, p. 5).
- Training: cosine learning rate, weight decay annealed on the same cosine from 1e-4 to 1e-5,
  progressive resolution, EMA (Sec. 3.4, p. 5, p. 6, Sec. 4, p. 6, p. 7).
- Benchmarking: iPhone 12 app on Core ML; input preallocated, one untimed run, then many runs
  (default 1000) with other apps closed; the minimum full round trip is reported. CPU: Ubuntu, Xeon
  Gold 5118 2.3 GHz. Desktop GPU: RTX 2080Ti, TensorRT 8.0.1.6, batch 1, median of 100 (Sec. 3.5,
  p. 6).

## Assumptions

- A1: Mobile latency is Core ML on an iPhone 12, full round trip, minimum over many runs; Table 14
  labels it ANE (Sec. 3.5, p. 6, Table 14, p. 11)
- A2: All platforms run fp16, except the Pixel 6 TPU, which runs int8 weights and activations
  (Table 14, p. 11)
- A3: Models run at 224×224; accuracy is ImageNet-1k validation top-1 (Sec. 4, p. 6, p. 7)
- A4: The model set is under-20M-parameter vision backbones, CNNs and transformers, converted from
  PyTorch; correlations and rankings depend on that mix (reader's inference, Sec. 3.1, p. 3,
  Sec. 4, p. 7)
- A5: MobileNetV3 is timed with its h-swish layers replaced by ReLU (App. B, p. 11)
- A6: The network is convolutional with BatchNorm, so branches are linear and can be folded
  (Sec. 3.3, p. 4, p. 5)
- A7: Training is from scratch, 300 epochs, on supervised classification (Sec. 4, p. 6)
- A8: Desktop CPU latency is that of a 2.3 GHz Xeon Gold 5118 under Ubuntu (Sec. 3.5, p. 6)
- A9: Desktop GPU latency is that of one RTX 2080Ti with TensorRT 8.0.1.6, batch 1, median of 100
  runs (Sec. 3.5, p. 6)
- A10: TinyNets are timed and scored with swish replaced by ReLU (Table 13, p. 8)

## Claims

- C1: Spearman correlation with latency (p-value). iPhone 12: FLOPs 0.47 (0.03), parameters 0.30
  (0.18). Desktop CPU: FLOPs 0.06 (0.80), parameters 0.07 (0.77). Moderate for FLOPs and weak for
  parameters on the phone, lower still on CPU [A1, A2, A4, A8] (Table 1, Sec. 3.1, p. 3)
- C2: Many models with more parameters have lower latency, likewise for FLOPs, and CNNs such as the
  MobileNets are faster than transformers of similar FLOPs and parameters [A1, A4] (Sec. 3.1, p. 3,
  Fig. 2, p. 4)
- C3: One 30-layer CNN, iPhone 12 ms by activation: ReLU 1.53, GELU 1.63, SE-ReLU 2.10, SiLU 2.54,
  Dynamic Shift-Max 57.04, DynamicReLU-A 273.49, DynamicReLU-B 242.14; the paper attributes this
  mostly to synchronisation costs [A1] (Table 2, p. 4, Sec. 3.2, p. 3)
- C4: In a 30-layer CNN, the baseline takes 1.53 ms, adding squeeze-excite 2.10 ms and adding skip
  connections 2.62 ms (global pooling synchronisation, branch memory access) [A1] (Table 3, Sec.
  3.2, p. 4)
- C5: ImageNet top-1 / parameters / FLOPs / iPhone 12 ms: S0 71.4 / 2.1M / 275M / 0.79; S1 75.9 /
  4.8M / 825M / 0.89; S2 77.4 / 7.8M / 1299M / 1.18; S3 78.1 / 10.1M / 1896M / 1.53; S4 79.4 /
  14.8M / 2978M / 1.86 [A1, A2, A3, A7] (Table 9, p. 7)
- C6: Same table, ms on iPhone 12 / Xeon CPU / 2080Ti, S0 to S4: 0.79 / 10.55 / 0.56, 0.89 / 13.04 /
  0.66, 1.18 / 14.87 / 0.72, 1.53 / 16.47 / 0.76, 1.86 / 26.60 / 0.95 [A1, A2, A3, A8, A9]
  (Table 9, p. 7)
- C7: Baselines (top-1, FLOPs, mobile ms): MobileNetV3-S 67.4, 56M, 0.83; MobileNetV1 70.6, 575M,
  0.95; MobileNetV2 72.0, 300M, 0.98; MNASNet-A1 75.2, 312M, 1.00; MobileNetV3-L 75.2, 219M, 1.09;
  EfficientNet-B0 77.1, 390M, 1.72; ShuffleNetV2-1.0 69.4, 146M, 0.68
  [A1, A2, A3, A5] (Table 9, p. 7)
- C8: MobileOne-S1 has more FLOPs and parameters than MobileNetV2 (825 vs 300M, 4.8 vs 3.4M) but is
  faster (0.89 vs 0.98 ms) and 3.9 points more accurate [A1, A2, A3] (Sec. 1, p. 1, Table 9, p. 7)
- C9: Transformer variants all take over 4 ms on the phone; S4 matches MobileFormer's 79.3% (79.4%,
  1.86 vs 70.76 ms, about 38× faster) [A1, A2, A3] (Sec. 4, p. 7)
- C10: S3 is 1 point above EfficientNet-B0 and 11% faster on mobile [A1, A2, A3] (Sec. 4, p. 7)
- C11: Train-time branches improve top-1, with / without: S0 71.4 / 69.6, S1 75.9 / 74.6, S3 78.1 /
  77.2; inference structure is the same [A6, A7] (Table 5, Sec. 3.3, p. 5)
- C12: Extra identical branches help mainly small variants. Top-1 for k = 1 to 5: S0 70.9, 70.7,
  71.3, 71.4, 71.1; S1 75.9, 75.7, 75.6, 75.6, 75.2 [A6, A7] (Table 6, Sec. 3.3, p. 5)
- C13: For S0, branches with k=1 lower final train loss by 3.4%, k=4 by about 1% more, and k=4
  lowers validation loss by 3.1% against no branches [A6, A7] (Fig. 4, p. 6)
- C14: S2 top-1: baseline 76.4, + progressive learning 76.8, + annealed weight decay 77.3, + EMA
  77.4 [A7] (Table 8, Sec. 3.4, p. 6)
- C15: With MEAL-V2 distillation S0-S4 reach 72.5, 77.4, 79.1, 80.0, 81.4%; S4 (14.8M) beats
  ResNet-50 (25.6M, 81.0%) [A3] (Table 10, p. 7)
- C16: SSDLite on COCO at 320, mAP: S1-S4 25.7, 26.6, 27.3, 29.4, against MobileNetV2 22.1,
  MNASNet-A1 23.0, MobileViT-S 27.7 [A6] (Table 11, p. 8, Sec. 4, p. 7)
- C17: DeepLab V3 mIoU, VOC / ADE20k: S0 73.7 / 33.1, S1 77.3 / 35.1, S4 without SE 80.1 / 38.2;
  MobileNetV2-1.0 75.7 / 34.1, MobileViT-S 79.1 / none [A6] (Table 11, p. 8)
- C18: Micro variants, top-1 / parameters / FLOPs / ms: µ0 58.5 / 0.57M / 68M / 0.45, µ1 66.2 /
  0.98M / 139M / 0.47, µ2 69.0 / 1.3M / 214M / 0.50; MicroNet-M1 to M3 have 6-20M FLOPs but take
  3.33-12.02 ms; TinyNet-E has 59.9%, 24M FLOPs, 0.49 ms [A1, A2, A3, A10] (Table 13, p. 8)
- C19: Pixel 6 TPU (int8) vs iPhone 12 (fp16) ms: S0 0.59 / 0.79, S1 0.79 / 0.89, S2 1.07 / 1.18,
  S3 1.28 / 1.53, S4 2.17 / 1.86; MobileNetV2-1.0 0.77 / 0.98, EfficientNet-B0 2.49 / 1.72
  [A1, A2, A3, A5] (Table 14, App. B.1, p. 11)
- C20: Out of distribution, ImageNet-C mCE (lower is better) / ImageNet-R / -Sketch top-1: S0 86.4
  / 32.9 / 19.3, S1 80.4 / 36.7 / 22.6, S2 73.6 / 40.0 / 26.4, S3 71.6 / 42.1 / 28.5, S4 68.1 / 41.8 /
  29.2; MobileNetV3-S 86.5 / 27.3 / 16.2, V3-L 77.1 / 33.9 / 22.6, MixNet-S 77.7 / 32.2 / 20.5,
  MobileNetV2-1.0 84.1 / 32.5 / 20.8, V2-1.4 78.9 / 36.0 / 23.7, EfficientNet-B0 72.2 / 36.6 / 25.0
  [A3] (Table 12, p. 8)
- C21: Top-1 under other recipes: MobileNetV1 with the S0-S1 recipe (CosLR+EMA+PL+AWD) gets 73.7,
  against 70.6 reported and 72.7 reproduced; the best EfficientNet-B0 row is 77.8 at 1.72 ms (S3:
  78.1 at 1.53) and the best MobileNetV2-1.4 row 76.2 at 1.36 ms (S2: 77.4 at 1.18), both their own
  recipe plus PL and AWD; under the MobileOne recipe EfficientNet-B0, MobileNetV3-L and MixNet-S
  get 74.9, 72.5 and 75.5, below their reported 77.1, 75.2 and 75.8 [A1, A3, A7] (Table 16, p. 14)

## Implementation notes

- 8 GPUs, effective batch 256, SGD with momentum, lr 0.1 cosine, label smoothing 0.1, EMA 0.9995;
  AutoAugment only for S2-S4, crops and flips for S0-S1 (source: Sec. 4, p. 6, p. 7,
  App. C.1, p. 13)
- Progressive schedule: epochs 0-38 at 160 px, strength 0.3; 39-113 at 192, 0.6; 114-300 at 224,
  1.0 (source: Table 15, p. 13)
- Per-variant (α, k) by stage and the micro variants' block counts (source: Table 7, p. 6,
  Table 17, p. 14)
- Code and weights: https://github.com/apple/ml-mobileone, not read (source: Abstract)
- The iPhone 12's SoC (Apple A14) is not named in the paper (source: assumption)
- Phone batch size is not stated (1 assumed); CPU thread count and batch size, the Pixel 6
  framework and its timing protocol are not given (source: assumption, Sec. 3.5, p. 6)
- The 30-layer test network of C3 and C4 is not specified (source: Sec. 3.2, p. 3)

## Limitations / open questions

- Accuracy lags large models; optical flow, depth and 3D tasks are untried (p. 9)
- Phone timings include platform overhead that may be a large fraction of the round trip, with no
  breakdown or control of the compute units available to the authors (Sec. 3.5, p. 6)
- The abstract's 2.3-point gain over EfficientNet-B0 "at similar latency" is S4 (1.86 ms) against
  1.72 ms (Abstract, Table 9, p. 7)
- "Lower latency even on CPU and GPU" doesn't hold row by row on CPU: S0 10.55 vs MobileNetV3-S
  10.38 ms, S1 13.04 vs MobileNetV1 10.65 ms (reader's check, Sec. 4, Table 9, p. 7)
- The text says MobileOne is much better on ImageNet-R and -Sketch and less corruption-robust than
  MobileNetV3-L. Table 12 is mixed: S0 is below V3-L on ImageNet-R, S1 ties V3-L on Sketch and
  trails MobileNetV2-1.4 there, and only S0 and S1 have a worse mCE than V3-L (Sec. 4, Table 12,
  p. 8)
- App. C.2 calls the other models' recipe gains slight and the remaining iso-latency gap large, yet
  MobileNetV1 gains 3.1 points on its reported figure (1.0 on the reproduced) and the gap to the
  best rows is 0.3 points at S3 and 1.2 at S2 (App. C.2, p. 13, Table 16, p. 14)
- The correlation table doesn't say how many or which models it covers (Table 1, p. 3)
- Clean accuracies in Table 12 (Timm weights) differ from Table 9, e.g. MobileNetV3-S 67.9 vs 67.4
  (Table 12, p. 8)
- Open question: the ANE label is the only statement of where the phone model ran; whether every
  layer ran on the Neural Engine is not shown.

## Related

- uses [[howard2017mobilenets]]: its depthwise-pointwise block is the base block; baseline.
- uses [[tan2021efficientnetv2]]: its progressive learning curriculum.
- related [[ma2018shufflenet]]: memory access cost and parallelism as latency factors beyond FLOPs.
- related [[sandler2018mobilenetv2]]: main baseline; similar depth scaling.
- related [[howard2019mobilenetv3]]: baseline, timed with ReLU in place of h-swish.
- related [[tan2019mnasnet]]: baseline.
- related [[tan2019efficientnet]]: baseline at S3 and S4 latency.
- related [[he2016deep]]: its skip connections are timed as a cost; ResNet distillation baselines.
- uses [[hu2018squeeze]]: the block timed in C3 and C4 and used in S4.
- related [[zhang2018shufflenet]]: cited among FLOP-optimised designs.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
