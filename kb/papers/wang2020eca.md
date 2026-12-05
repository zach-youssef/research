---
id: wang2020eca
title: "ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks"
authors: [Qilong Wang, Banggu Wu, Pengfei Zhu, Peihua Li, Wangmeng Zuo, Qinghua Hu]
year: 2020
venue: CVPR 2020
url: https://arxiv.org/abs/1910.03151
arxiv: 1910.03151
doi:
pdf_sha256: da52fa676a74bf99960249be093e6f3f986f11b69926e09bf90ba12d14a8ca5f
tags: [channel-attention, squeeze-excitation, convolutional-network, efficient-architecture, image-classification, object-detection, instance-segmentation]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks

<!-- Copy read: arXiv v4 (12 pages, Appendices I-III on pp. 10-12). Licence: arXiv's
non-exclusive distribution licence (abstract page); the note paraphrases and copies no figures. -->

## TL;DR

Replaces SE's two bottleneck FC layers with one short 1D convolution over pooled channel features:
80 extra parameters on ResNet-50 (SE: 2.4M) for 77.48% ImageNet top-1 against 75.20% plain and
76.71% SE. Speed is measured on a desktop GPU only.

## Problem

Channel attention helps CNNs, but later modules add accuracy by adding complexity. SE also reduces
dimensionality, which breaks the direct link between a channel and its weight (Sec. 1, p. 1, p. 2,
Sec. 3.1, p. 3).

## Method

- SE: `ω = σ(W2 ReLU(W1 y))`, `y` the global average pool, `W1`, `W2` of size C×C/r and C/r×C
  (Eq. 1-2, p. 3).
- ECA: `ω = σ(C1D_k(y))`, a 1D convolution of kernel `k` over the channel axis, shared by all
  channels, `k` parameters, no reduction; `ω` rescales the feature map (Eq. 8-9, p. 4).
- Adaptive kernel: `k = |log2(C)/γ + b/γ|_odd` (nearest odd), γ = 2, b = 1 (Eq. 12, p. 5). The
  printed PyTorch code takes `t = int(...)` and uses `t` if odd else `t + 1` (Fig. 3, p. 5).
- ECA-Net puts ECA where SE would go, in the same configuration (Sec. 3.3, p. 5, p. 6); in
  MobileNetV2, before the residual connection of each bottleneck (Sec. 4.2.2, p. 7).
- Speed: frames per second for training and inference, publicly available models on a PC with four
  RTX 2080Ti GPUs and a Xeon Silver 4112 CPU (Sec. 4.1, p. 5, p. 6, Sec. 4.2.2, p. 7).

## Assumptions

- A1: The backbone is a convolutional network, with attention applied per block to globally
  average-pooled channels (Sec. 3.3, p. 5)
- A2: Supervised ImageNet training with the backbones' standard recipes, evaluated at 224 center
  crop (Sec. 4.1, p. 5)
- A3: Some baseline numbers are copied from other papers, trained by others, and are comparable
  (reader's inference, Sec. 4.2.2, p. 7)
- A4: Speed is that of the authors' desktop GPU setup (Sec. 4.1, p. 5, p. 6)
- A5: Detectors are fine-tuned from the ImageNet-pretrained backbones, with MMDetection defaults
  (Sec. 4.1, p. 5, Sec. 4.3, p. 7)
- A6: Neighbouring channel indices are a useful set to interact, though channel order carries no
  built-in meaning (reader's inference, Sec. 3.2.2, p. 4)

## Claims

- C1: On ResNet-50 (24.37M, 3.86 GFLOPs), ECA adds 80 parameters and 4.7e-4 GFLOPs and gains 2.28
  points of top-1 [A1, A2] (Sec. 1, p. 2, Abstract)
- C2: Dimensionality reduction hurts channel attention. ResNet-50 top-1: none 75.20, SE 76.71,
  no-parameter sigmoid of the pool 76.00, one weight per channel 77.07, full C×C matrix 77.42
  [A1, A2] (Table 2, p. 3, Sec. 3.2.1, p. 3, p. 4)
- C3: Group-wise variants (76.95, 76.98, 76.96) don't beat one weight per channel (77.07); local
  per-channel kernels (77.35) and the shared kernel with k=3 (77.43) do about as well as the full
  matrix (77.42) with far fewer parameters [A1, A2, A6] (Table 2, p. 3, Sec. 3.2.2, p. 4)
- C4: ResNet-50, parameters / GFLOPs / train FPS / inference FPS / top-1: plain 24.37M / 3.86 /
  1024 / 1855 / 75.20; SE 26.77M / 3.87 / 759 / 1620 / 76.71; CBAM 26.77M / 3.87 / 472 / 1213 /
  77.34; ECA 24.37M / 3.86 / 785 / 1805 / 77.48 [A2, A3, A4] (Table 3, p. 6)
- C5: Other ResNet-50 modules, parameters / GFLOPs / top-1: A2-Net 33.00M / 6.50 / 77.00; GCNet
  28.08M / 3.87 / 77.70; GSoP-Net1 28.05M / 6.18 / 77.68; AA-Net (different augmentation and
  learning rates) 25.80M / 4.15 / 77.70, all against ECA's 77.48 [A2, A3] (Table 3, p. 6)
- C6: ResNet-101, parameters / train FPS / inference FPS / top-1: plain 42.49M / 386 / 1174 /
  76.83; SE 47.01M / 367 / 1044 / 77.62; ECA 42.49M / 380 / 1089 / 78.65. ResNet-152: plain 57.40M
  / 281 / 815 / 77.58; SE 63.68M / 268 / 761 / 78.43; ECA 57.40M / 279 / 785 / 78.92
  [A2, A3, A4] (Table 3, p. 6)
- C7: MobileNetV2, parameters / MFLOPs / train FPS / inference FPS / top-1: plain 3.34M / 319.4 /
  711 / 2086 / 71.64; SE (r=8) 3.40M / 320.1 / 671 / 2000 / 72.42; ECA 3.34M / 319.9 / 676 / 2010 /
  72.56, so ECA's edge over SE is 0.14 points, 0.06M parameters and 10 FPS [A1, A2, A4]
  (Table 3, p. 6, Sec. 4.2.2, p. 7)
- C8: ResNet-18 / 34 top-1: plain 70.40 / 73.31, SE 70.59 / 73.87, CBAM 70.73 / 74.01, ECA 70.78 /
  74.21; ECA's parameters equal the plain net's (11.148M, 20.788M) [A2, A3] (Table 7, App. I, p. 10)
- C9: ECA-Net101 (78.65, 42.49M, 7.35 GFLOPs) beats ResNet-200 (78.20, 74.45M, 14.10 GFLOPs), and
  ECA-Net50 is comparable to DenseNet-264, DenseNet-161 and Inception-v3 [A2, A3] (Table 4, Sec.
  4.2.3, p. 7)
- C10: The best fixed kernel is k=9 for ResNet-50 and k=5 for ResNet-101, with accuracy varying
  about 0.15 and 0.5 points over k = 3 to 9; the adaptive kernel usually beats fixed ones, and
  every k beats SE [A1, A2] (Sec. 4.2.1, Fig. 4, p. 6)
- C11: COCO box AP, plain / SE / ECA: Faster R-CNN R-50 36.4 / 37.7 / 38.0, R-101 38.7 / 39.6 /
  40.3; Mask R-CNN 37.2 / 38.7 / 39.0, 39.4 / 40.7 / 41.3; RetinaNet 35.6 / 37.1 / 37.3, 37.7 /
  38.7 / 39.1 [A5] (Table 5, p. 8)
- C12: Mask R-CNN instance-segmentation AP, plain / SE / ECA: R-50 34.1 / 35.4 / 35.6, R-101 35.9 /
  36.8 / 37.4; on R-50 a GC block gets 35.7 [A5] (Table 6, p. 8)
- C13: A second stacked 1D convolution gains only about 0.1%, and more degrade accuracy [A1, A2]
  (App. II, p. 10)
- C14: In ResNet-50, ECA's channel weights differ more between classes in later blocks than SE's,
  which the authors read as better discrimination [A1, A2] (App. III, p. 10, p. 12, Fig. 6, p. 11)

## Implementation notes

- ResNets: random 224 crops and flips, SGD, weight decay 1e-4, momentum 0.9, batch 256, 100 epochs,
  lr 0.1 divided by 10 every 30. MobileNetV2: 400 epochs, weight decay 4e-5, batch 96, lr 0.045 with a
  "linear decay rate of 0.98" whose unit is not stated. Evaluation resizes the short side to 256 (source: Sec. 4.1, p. 5)
- The 1D convolution has no bias, padding `int(k/2)` (source: Fig. 3, p. 5)
- Follow the code rather than "nearest odd" when they differ (source: assumption, from Eq. 12 and
  Fig. 3, p. 5)
- Speed batch size, precision and framework version are not given (source: Sec. 4.1, p. 5, p. 6)
- Official code: https://github.com/BangguWu/ECANet, not read (source: footnote 1, p. 5)

## Limitations / open questions

- No phone, CPU or NPU latency; all speeds are desktop-GPU FPS (reader's observation, Table 3, p. 6)
- The text says ECA-Net50 keeps the plain ResNet-50's speed; inference is close (1805 vs 1855 FPS)
  but training is 785 vs 1024 FPS (Sec. 4.2.2, p. 7, Table 3, p. 6)
- Zero extra parameters and near-zero FLOPs don't mean free: on MobileNetV2 ECA runs at 2010 FPS,
  SE 2000, plain 2086 (reader's reading, Table 3, p. 6)
- 80 parameters equals 16 blocks of k=5. On ResNet-50's 2048-channel blocks Eq. 12 gives 6, a tie
  between 5 and 7 under "nearest odd"; the printed code gives 7, for a total of 13×5 + 3×7 = 86
  (reader's computation, Eq. 12, Fig. 3, p. 5)
- Plain ResNet-50 top-5 is 92.25 in Table 2 and 92.52 in Table 3 (p. 3, p. 6)
- The text gives RetinaNet R-50 a 1.8-point AP gain over plain; Table 5 gives 1.7 (Sec. 4.3.3, p. 8)
- ResNet, SE and CBAM rows are partly copied from their papers; no seed spread is given, and the
  ECA-SE gaps on small nets are 0.14-0.34 points (reader's observation, Table 3, p. 6, Table 7,
  p. 10)
- Future work: more architectures (ResNeXt, Inception) and combining with spatial attention
  (Sec. 5, p. 8)

## Related

- related [[he2016deep]]: the ResNet backbones and baselines.
- related [[sandler2018mobilenetv2]]: the lightweight backbone.
- related [[ma2018shufflenet]]: cited for group convolution's memory access cost.
- extends [[hu2018squeeze]]: replaces its bottleneck FC layers with a 1D convolution; main
  baseline.
- related [[zhang2018shufflenet]]: cited for depthwise and group convolutions.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
