---
id: ding2021repvgg
title: "RepVGG: Making VGG-style ConvNets Great Again"
authors: [Xiaohan Ding, Xiangyu Zhang, Ningning Ma, Jungong Han, Guiguang Ding, Jian Sun]
year: 2021
venue: CVPR 2021 (arXiv v3 read)
url: https://arxiv.org/abs/2101.03697
arxiv: 2101.03697
doi:
pdf_sha256: 3a3c24c0d3b7dd27d0b5c7451c4b3e463d32baba6cb7175a32f5d921151c6b04
tags: [convolutional-network, structural-reparameterization, vgg, efficient-architecture, latency, memory-access-cost, flops, image-classification, segmentation]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# RepVGG: Making VGG-style ConvNets Great Again

<!-- Copy read: arXiv v3 (10 pages: main text pp. 1-8, references pp. 9-10; no appendix). Licence:
arXiv's non-exclusive distribution licence (abstract page); the note paraphrases and copies no
figures. -->

## TL;DR

Trains with 3×3, 1×1 and identity branches, then folds them with their BNs into one 3×3 conv, giving
a plain 3×3-and-ReLU network. On ImageNet with a 1080Ti (batch 128), RepVGG-A2 is 76.48% at 1322
images/s against ResNet-50's 76.31% at 719; the largest models pass 80% top-1. No phone timings.

## Problem

Multi-branch and depthwise or shuffle designs are harder to implement and customise, use more
memory and may be slow despite low FLOPs; plain VGG-style networks are fast but far less accurate
(Sec. 1, p. 1, Sec. 3.2, p. 4).

## Method

- Training block: `y = x + g(x) + f(x)` (identity, 1×1, 3×3), each branch followed by its own BN,
  then ReLU after the sum; identity only where input and output dimensions match (Sec. 3.2, p. 4,
  Sec. 3.3, p. 5, Fig. 2, Eq. 1).
- Inference-mode BN on channel i: `(M_i - μ_i)·γ_i/σ_i + β_i`, with μ, σ the accumulated mean and
  standard deviation and γ, β the learned scale and bias (Eq. 2, p. 5).
- Fold each conv+BN into a conv with bias: `W'_i = (γ_i/σ_i)·W_i`, `b'_i = β_i - μ_i·γ_i/σ_i`
  (Eq. 3, Eq. 4, p. 5).
- The identity branch is a 1×1 conv with an identity-matrix kernel and is folded the same way.
  Zero-pad both 1×1 kernels to 3×3 and add all three kernels and all three biases (Sec. 3.3, p. 5,
  Fig. 4).
- Conditions: 3×3 and 1×1 have the same stride and the 1×1 padding is one pixel less (0 when the
  3×3 pads 1) (p. 5); a groupwise 3×3 needs the same group count on its 1×1 (Sec. 3.4, p. 6).
- Architecture: five stages, each starting with stride 2, no max pooling, global average pooling
  and one linear layer. Layers per stage: A = 1, 2, 4, 14, 1; B = 1, 4, 6, 16, 1. Widths:
  min(64, 64a), 64a, 128a, 256a, 512b (Sec. 3.4, p. 5, p. 6, Table 2).
- Multipliers (a, b): A0 (0.75, 2.5), A1 (1, 2.5), A2 (1.5, 2.75); B0 (1, 2.5), B1 (2, 4),
  B2 (2.5, 5), B3 (3, 5) (Table 3, p. 6).
- g2/g4 variants make the 3rd, 5th, …, 21st layers (and in B also the 23rd, 25th, 27th) groupwise
  with 2 or 4 groups; no two groupwise layers are adjacent (Sec. 3.4, p. 6).

## Assumptions

- A1: Speeds are GPU throughput on an NVIDIA 1080Ti at batch 128, fp32, single crop, with every
  model's conv-BN pairs folded (Sec. 4.1, p. 6, Table 4, p. 7, Fig. 1, p. 1)
- A2: Supervised ImageNet-1K classification; input 224 (300 for EfficientNet-B3) (Sec. 4.1, p. 6,
  Fig. 1)
- A3: 120-epoch training with only random crop and left-right flip, baselines re-implemented with
  the same settings (Sec. 4.1, p. 6, Table 4, p. 7)
- A4: 200-epoch training with warmup, cosine schedule, label smoothing, mixup and AutoAugment
  (Sec. 4.1, p. 6, Table 5)
- A5: 3×3 convolution is highly optimised (Winograd at stride 1) by the library and hardware, e.g.
  cuDNN on GPU or MKL on CPU (Sec. 2.4, p. 3)
- A6: ImageNet-pretrained backbones in PSPNet on Cityscapes; speed at batch 16, 713×713, fp32,
  1080Ti (Sec. 4.3, p. 8, Table 8)
- A7: BN at inference uses fixed accumulated statistics, so each branch is a linear map of its
  input with no nonlinearity before the sum (reader's inference, Eq. 1-4, p. 5)

## Claims

- C1: A trained multi-branch block (3×3 + BN, 1×1 + BN, identity BN) converts exactly into one 3×3
  conv with bias, given matching stride and padding [A7] (Sec. 3.3, p. 5, Eq. 1-4)
- C2: The equivalence holds at inference only: a plain conv cannot be built to train like the block,
  as accuracy falls when BN is removed from the identity branch (74.18% against 75.14%,
  RepVGG-B0) and rises when ReLU is added to the branches (75.69%) [A2, A3]
  (Sec. 4.2, p. 8, Table 7)
- C3: FLOPs do not precisely reflect speed: they miss memory access cost and degree of parallelism;
  VGG-16 has 8.4× the FLOPs of EfficientNet-B3 yet runs 1.8× faster on a 1080Ti [A1, A2, A5]
  (Sec. 1, p. 1, Sec. 3.1, p. 3, p. 4)
- C4: A residual block that keeps the feature size peaks at 2× the input's size in feature-map
  memory against 1× for a plain stack [] (Sec. 3.1, p. 4, Fig. 3)
- C5: Operator-level speed (1080Ti, cuDNN 7.5.0, batch 32, 2048 in and out channels, 56×56,
  stride 1, mean of 10 runs after warmup), kernel: GFLOPs / ms / theoretical TFLOPS = 1×1:
  420.9 / 84.5 / 9.96; 3×3: 3788.1 / 198.8 / 38.10; 5×5: 10522.6 / 2092.5 / 10.57; 7×7:
  20624.4 / 4394.3 / 9.38, so 3×3 has about 4× the computational density [A5]
  (Table 1, p. 4, Sec. 2.4, p. 3)
- C6: Table 4 rows, top-1 % / images/s / parameters M / theoretical GFLOPs: RepVGG-A0
  72.41/3256/8.30/1.4; A1 74.46/2339/12.78/2.4; B0 75.14/1817/14.33/3.1; A2 76.48/1322/25.49/5.1;
  B1g4 77.58/868/36.12/7.3; B1g2 77.78/792/41.36/8.8; B1 78.37/685/51.82/11.8; B2g4
  78.50/581/55.77/11.3; B2 78.78/460/80.31/18.4 [A1, A2, A3] (Table 4, p. 7)
- C7: Table 4 baselines, same columns: ResNet-18 71.16/2442/11.68/1.8; ResNet-34
  74.17/1419/21.78/3.7; EfficientNet-B0 75.11/829/5.26/0.4; ResNet-50 76.31/719/25.53/3.9;
  RegNetX-3.2GF 77.98/671/15.26/3.2; ResNeXt-50 77.46/484/24.99/4.2; ResNet-101
  77.21/430/44.49/7.6; VGG-16 72.21/415/138.35/15.5; ResNet-152 77.78/297/60.11/11.3; ResNeXt-101
  78.42/295/44.10/8.0 [A1, A2, A3] (Table 4, p. 7)
- C8: RepVGG-A2 runs 83% faster than ResNet-50 with 0.17 points more top-1, and B1g4 101% faster
  than ResNet-101 with 0.37 more; A0 is 33% faster than ResNet-18 with 1.25 more [A1, A2, A3]
  (Sec. 4.1, p. 6, Abstract, Table 4)
- C9: With 200-epoch training, top-1 % / images/s / parameters M / GFLOPs: RepVGG-B2g4
  79.38/581/55.77/11.3; B3g4 80.21/464/75.62/16.1; B3 80.52/363/110.96/26.2; RegNetX-12GF
  80.55/277/46.05/12.1; EfficientNet-B3 79.31/224/12.19/1.8 [A1, A2, A4] (Table 5, p. 7)
- C10: RepVGG passes 80% top-1, the first plain model to do so to the authors' knowledge; B3 is 31%
  faster than RegNetX-12GF (at 0.03 points lower top-1) [A1, A2, A4]
  (Sec. 4.1, p. 6, Table 5, Abstract)
- C11: Winograd multiplications are a better speed proxy on GPU than theoretical FLOPs (ResNet-152
  is slower than VGG-16 with fewer FLOPs, 11.3B against 15.5B, but more Wino MULs, 8.1B against
  6.9B); measured speed should remain the standard [A1, A5] (Sec. 4.1, p. 7, Table 4)
- C12: RepVGG-B0 ablation (identity, 1×1 branches: top-1 / unconverted images/s): neither
  72.39% / 1810; identity only 74.79% / 1569; 1×1 only 73.15% / 1230; both 75.14% / 1061. All
  convert to the same final structure; converted B0 runs at 1817 [A1, A2, A3]
  (Table 6, p. 8, Table 4, Sec. 4.2, p. 7)
- C13: Other variants of RepVGG-B0: identity without BN 74.18%, BN after addition 73.52%, ReLU in
  each branch 75.69% (not convertible), DiracNet 73.97%, adding an identity kernel directly 73.51%,
  asymmetric conv block 73.58%, ResNet-style reorganisation 74.56%, full 75.14% [A2, A3]
  (Table 7, p. 8, Sec. 4.2, p. 7)
- C14: Replacing every 3×3 conv in ResNet-50 with a RepVGG block gives 76.34%, only 0.03 above the
  baseline, so this is not a generic over-parameterisation gain [A2, A3] (Sec. 4.2, p. 8)
- C15: Cityscapes validation, mIoU / pixel accuracy / images/s: B1g2-fast 78.88/96.19/10.9;
  ResNet-50 77.17/95.99/10.4; B1g2 78.70/96.27/8.0; B2-fast 79.52/96.36/6.9; ResNet-101
  78.51/96.30/6.7; B2 80.57/96.50/4.5 ("fast" dilates only the last 5 layers) [A6]
  (Table 8, Sec. 4.3, p. 8)
- C16: RepVGG targets GPUs and specialised hardware, not parameter count; it may be less favoured
  than MobileNets and ShuffleNets on low-power devices [] (Sec. 4.4, p. 8)
- C17: A single operator type (3×3 conv + ReLU) would let a specialised inference chip hold more
  such units and less memory; argued, not measured [] (Sec. 1, p. 2, Sec. 3.1, p. 4)

## Implementation notes

- 120-epoch recipe: batch 256 over 8 GPUs, SGD momentum 0.9, learning rate 0.1 with cosine
  annealing, weight decay 1e-4 on conv and linear kernels (source: Sec. 4.1, p. 6)
- Speed procedure: 50 warmup batches, then 50 timed (source: Sec. 4.1, p. 6)
- Segmentation: poly learning rate (base 0.01, power 0.9), weight decay 1e-4, batch 16 over 8
  GPUs, 40 epochs (source: Sec. 4.3, p. 8)
- Eq. 2-3 omit BN's epsilon; a conversion has to use the same `σ = sqrt(var + eps)` as the
  framework's BN to match (source: assumption)
- With groups, the identity kernel must be built per group (ones at channel i modulo the input
  channels per group); the paper describes only the dense identity (source: assumption)
- The Wino MULs column of Tables 4 and 5 (the paper's proposed better GPU proxy) is left out of
  this note except where C11 uses it (source: Table 4, Table 5, p. 7)
- Code and models: https://github.com/megvii-model/RepVGG, not read here (source: Abstract, p. 1)

## Limitations / open questions

- Parameter- and FLOP-heavy against the searched or designed baselines: e.g. B3 has 110.96M and 26.2 GFLOPs
  against RegNetX-12GF's 46.05M and 12.1 (Table 5, p. 7).
- All speeds are batch-128 (segmentation batch-16) throughput on one desktop GPU; no single-image
  latency, CPU, phone GPU or NPU is timed, and memory use is not measured (Table 4, p. 7).
- The current implementation of dilated 3×3 conv is slow despite equal FLOPs (Sec. 4.3, p. 8).
- No test of how the converted network behaves under quantisation (reader's observation).
- Sec. 3.1 says VGG-16 has 8.4× EfficientNet-B3's FLOPs; the tables' 15.5B and 1.8B give 8.6×
  (p. 3, p. 7).
- Open question: for small networks at batch 1 on a phone, does a plain 3×3 stack still beat
  depthwise designs at equal accuracy? The paper itself doubts the low-power case (C16).

## Related

- uses [[simonyan2015very]]: the plain 3×3 VGG style and VGG-16 as baseline.
- uses [[he2016deep]]: identity and 1×1 shortcut branches, and ResNets as the main baselines.
- uses [[ma2018shufflenet]]: memory access cost and fragmentation as why FLOPs miss speed.
- related [[zhang2018shufflenet]]: named as likely better for low-power devices.
- related [[tan2019efficientnet]]: baseline with low FLOPs and low GPU throughput.
- related [[li2017pruning]]: cited for channel pruning, which plain topologies make easier.
- related [[howard2017mobilenets]]: named as likely better for low-power devices.
- related [[sandler2018mobilenetv2]]: named with MobileNets for low-power devices.
- related [[howard2019mobilenetv3]]: named with MobileNets for low-power devices.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
