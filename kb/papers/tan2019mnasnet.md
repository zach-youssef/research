---
id: tan2019mnasnet
title: "MnasNet: Platform-Aware Neural Architecture Search for Mobile"
authors: [Mingxing Tan, Bo Chen, Ruoming Pang, Vijay Vasudevan, Mark Sandler, Andrew Howard, Quoc V. Le]
year: 2019
venue: CVPR 2019 (arXiv v3 read)
url: https://arxiv.org/abs/1807.11626
arxiv: 1807.11626
doi:
pdf_sha256: 2fc643814c9822a63ebf97fb55933a2b4995f627d54870ca880e9e97d47aa2b2
tags: [convolutional-network, neural-architecture-search, efficient-architecture, on-device, latency, squeeze-and-excitation, image-classification, object-detection]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# MnasNet: Platform-Aware Neural Architecture Search for Mobile

<!-- Copy read: arXiv v3 (9 pages: main text pp. 1-8, references p. 9; no appendix). Licence:
arXiv's non-exclusive distribution licence (abstract page); the note paraphrases and copies no
figures. -->

## TL;DR

Architecture search by reinforcement learning whose reward combines ImageNet accuracy with latency
measured on a real phone. MnasNet-A1: 75.2% top-1 at 78 ms on one Pixel 1 big core (312M
mult-adds), against MobileNetV2's 72.0% at 75 ms.

## Problem

Mobile networks must trade accuracy against speed over a very large design space. Earlier searches
used FLOPS as a proxy for latency, which is often inaccurate (MobileNetV1 and NASNet-A: 575M
against 564M mult-adds but 113 ms against 183 ms), and repeated a few searched cells, which rules
out layer diversity (Sec. 1, p. 2, Sec. 4.1, p. 3).

## Method

- Objective: maximise `ACC(m) · (LAT(m)/T)^w`, with `w = α` if `LAT(m) ≤ T` and `β` otherwise
  (Eq. 2, Eq. 3, Sec. 3, p. 3). `α = 0, β = -1` makes the target `T` a near-hard limit;
  `α = β = -0.07` a soft one, chosen so that doubling latency for 5% relative accuracy scores the
  same (Sec. 3, p. 3, Fig. 3).
- `LAT(m)` is measured by running each sampled model on phones, not estimated (Sec. 4.2, p. 5).
- Factorized hierarchical search space: the network is a sequence of blocks; each block repeats one
  searched layer, and blocks may differ (Sec. 4.1, p. 3, p. 4, Fig. 4). Per block: operation
  (convolution, depthwise convolution, inverted bottleneck [[sandler2018mobilenetv2]]), kernel 3×3
  or 5×5, squeeze-and-excitation (SE) ratio 0 or 0.25, skip (pooling, identity or none), output
  filters (0.75, 1.0 or 1.25 times MobileNetV2's), layer count (MobileNetV2's plus -1, 0 or +1).
- Size: with 432 choices per block, 5 blocks and 3 layers on average, about 10^13 networks, against
  10^39 for a per-layer space (Sec. 4.1, p. 4).
- Search: an RNN controller emits the choices as tokens and is updated with PPO
  ([[schulman2017proximal]]) to maximise the expected reward (Eq. 5, Sec. 4.2, p. 4, p. 5).
- Depthwise separable cost, `H×W` input, `K×K` kernel, `M` to `N` channels:
  `H·W·M·(K·K + N)` mult-adds (Eq. 4, p. 4).
- MnasNet-A1 (Fig. 7a, p. 8): 224×224×3; 3×3 convolution (32 channels); SepConv 3×3 ×1 (16);
  MBConv6 3×3 ×2 (24); MBConv3 5×5 with SE ×3 (40); MBConv6 3×3 ×4 (80); MBConv6 3×3 with SE ×2
  (112); MBConv6 5×5 with SE ×3 (160); MBConv6 3×3 ×1 (320); pooling and classifier. The digit
  after MBConv is the expansion factor.

## Assumptions

- A1: Latency is that of a Google Pixel 1 phone's big CPU core, single-threaded, batch size 1
  (Sec. 5, p. 5, Table 1, p. 5)
- A2: The task is supervised image classification, searched on ImageNet training images (50K held
  out, 5 training epochs per sample) and scored after full training (Sec. 5, p. 5)
- A3: The networks come from the factorized hierarchical space of convolutional blocks, discretised
  around MobileNetV2 (Sec. 4.1, p. 4)
- A4: COCO detection uses the network as the backbone of SSDLite at 320×320 input (Sec. 5, p. 5,
  Sec. 6.3, p. 7)
- A5: The search has a large compute budget: about 8K sampled models, 4.5 days on 64 TPUv2 devices
  (Sec. 5, p. 5)

## Claims

- C1: FLOPS is often an inaccurate proxy for latency: MobileNetV1 and NASNet-A have 575M and 564M
  mult-adds but 113 ms and 183 ms [A1] (Sec. 1, p. 2, Table 1, p. 5)
- C2: ImageNet top-1 / parameters / mult-adds / latency: MnasNet-A1 75.2% / 3.9M / 312M / 78 ms;
  A2 75.6% / 4.8M / 340M / 84 ms; A3 76.7% / 5.2M / 403M / 103 ms; all three from one search with
  T = 75 ms [A1, A2, A3, A5] (Table 1, p. 5, Sec. 6.1, p. 5, p. 6)
- C3: The comparison rows are: MobileNetV1 70.6% / 4.2M / 575M / 113 ms; MobileNetV2 72.0% / 3.4M /
  300M / 75 ms; MobileNetV2 (1.4x) 74.7% / 6.9M / 585M / 143 ms; NASNet-A 74.0% / 5.3M / 564M /
  183 ms; AmoebaNet-A 74.5% / 5.1M / 555M / 190 ms [A1, A2] (Table 1, p. 5)
- C4: MnasNet-A1 is 1.8x faster than MobileNetV2 (1.4x) with 0.5 points more top-1, and 2.3x faster
  than NASNet-A with 1.2 points more [A1, A2] (Sec. 6.1, p. 6, Table 1, p. 5)
- C5: MnasNet-A3 is slightly more accurate than ResNet-50 with 4.8x fewer parameters and 10x fewer
  mult-adds [A2] (Sec. 6.1, p. 6)
- C6: Without SE in the search space, MnasNet-B1 gets 74.5% at 77 ms, still ahead of MobileNetV2
  (72.0%, 75 ms) and NASNet (74.0%, 183 ms) [A1, A2, A5] (Table 2, p. 6)
- C7: At depth multipliers (the paper's term for scaling channel counts) 0.35, 0.5, 0.75, 1.0, 1.4,
  MnasNet-A1 gets 64.1, 68.9, 73.3, 75.2, 77.2% against MobileNetV2's 60.3, 65.4, 69.8, 72.0,
  74.7%, over a latency range of about 20 to 160 ms [A1, A2] (Fig. 5a, Sec. 6.2, p. 6)
- C8: At input sizes 96, 128, 160, 192, 224, MnasNet-A1 gets 64.4, 69.1, 72.0, 74.0, 75.2% against
  MobileNetV2's 60.3, 65.3, 68.8, 70.7, 72.0%, a gain of up to 4.1 points [A1, A2]
  (Fig. 5b, Sec. 6.2, p. 6)
- C9: At about 22 ms and 224×224, a new search beats scaling a base model down: params / mult-adds /
  latency / top-1 are MobileNetV2 0.35x 1.66M / 59M / 21.4 ms / 60.3%; MnasNet-A1 0.35x 1.7M / 63M
  / 22.8 ms / 64.1%; search1 1.9M / 65M / 22.0 ms / 64.9%; search2 2.0M / 68M / 23.2 ms / 66.0%
  [A1, A2, A3, A5] (Table 4, Sec. 6.2, p. 7)
- C10: As SSDLite backbone on COCO test-dev, MnasNet-A1 gets mAP 23.0 with 4.9M parameters, 0.8B
  mult-adds and 203 ms, against MobileNetV1 22.2 / 5.1M / 1.3B / 270 ms and MobileNetV2 22.1 /
  4.3M / 0.8B / 200 ms [A1, A4] (Table 3, Sec. 6.3, p. 7)
- C11: That detector is comparable to SSD300 (mAP 23.0 against 23.2) with 7.4x fewer parameters and
  42x fewer mult-adds [A4] (Sec. 6.3, p. 7)
- C12: A hard latency limit (α = 0, β = -1) concentrates samples on faster models; the soft one
  (α = β = -0.07) explores a wider latency range, from under 40 ms to over 110 ms, around the 75 ms
  target, so one search yields several Pareto-optimal models [A1, A2] (Sec. 7.1, Fig. 6, p. 7)
- C13: Single-objective search in a cell space gives 183 ms / 74.0%; adding the latency objective
  gives 100 ms / 72.0%; adding the factorized space too gives 78 ms / 75.2% [A1, A2]
  (Table 5, Sec. 7.2, p. 8)
- C14: Layer diversity matters: against A1 (75.2%, 78 ms), repeating one layer type gives MBConv3
  3×3 71.8% / 63 ms, MBConv3 5×5 72.5% / 79 ms, MBConv6 3×3 74.9% / 116 ms, MBConv6 5×5 75.6% /
  146 ms, with the same layer count and filter sizes [A1, A2] (Table 6, Sec. 7.3, p. 8)
- C15: Searching on a small proxy task such as CIFAR-10 does not work once latency is in the
  objective, since the model usually has to be scaled up for the larger problem [A1]
  (Sec. 5, p. 5)

## Implementation notes

- Full ImageNet training: RMSProp with decay and momentum 0.9, batchnorm momentum 0.99, weight
  decay 1e-5, dropout 0.2 on the last layer, learning rate from 0 to 0.256 over 5 epochs then
  ×0.97 every 2.4 epochs, batch 4K, Inception preprocessing at 224×224 (source: Sec. 5, p. 5)
- Number of full-training epochs is not stated (source: Sec. 5, p. 5)
- The search used the NASNet RNN controller; 15 top models went to full ImageNet training and 1 to
  COCO (source: Sec. 5, p. 5)
- Neither the inference framework nor the numeric precision of the latency measurements is stated;
  latencies are measured, mult-adds counted (source: Table 1, Sec. 5, p. 5)
- Table 3 says latency is on a Pixel 1 phone and does not restate core, threads or batch size; A1's
  settings applying to it is a guess (source: assumption)
- The acknowledgements thank the TensorFlow Lite team, which suggests TensorFlow Lite was the
  framework timed (source: assumption)
- Official code: https://github.com/tensorflow/tpu/tree/master/models/official/mnasnet, not read
  here (source: Abstract, p. 1)

## Limitations / open questions

- The abstract's "1.8x faster than MobileNetV2 with 0.5% higher accuracy" is against the 1.4x
  model (143 ms); the 1.0 model is slightly faster than A1 (75 against 78 ms) (p. 1, Table 1, p. 5).
- The introduction says MnasNet beats MobileNetV2 by 3.0 points at similar latency; Table 1 gives
  3.2 (p. 2, p. 5).
- The introduction says the detector improves latency over both MobileNets, but Table 3 has 203 ms
  against MobileNetV2's 200 ms (p. 2, p. 7).
- Sec. 6.3 says the Table 2 models are used for detection; Table 3 reports only A1 (p. 7).
- Sec. 5 says about 8K models are sampled; Fig. 6 plots 3000 (p. 5, p. 7).
- Table 1's "ShuffleNetV2 (2x)" (597M, 75.4%) matches the ShuffleNet V2 paper's variant with SE,
  not its plain 2x model (reader's cross-check with arXiv 1807.11164, Table 8) (p. 5).
- Fig. 5 gives accuracies as labels but latencies only as plotted points. Read from the figure
  (approximate), MnasNet-A1 takes about 18, 29, 41, 57, 78 ms at inputs 96 to 224 (p. 6).
- Open question (reader's arithmetic on Table 4 and Fig. 5): at 60 Hz the budget is 16.7 ms, below
  every Table 4 model (21.4 to 23.2 ms on one Pixel 1 core at 224×224).
- Open question: only one phone CPU is measured; whether the found architectures stay the best on
  GPUs, NPUs or other runtimes is not tested.

## Related

- uses [[sandler2018mobilenetv2]]: inverted bottleneck as a search choice and the reference point
  for layer and filter counts; main baseline.
- uses [[schulman2017proximal]]: PPO updates the search controller.
- related [[howard2017mobilenets]]: depthwise separable convolution, width and resolution scaling;
  baseline.
- related [[he2016deep]]: ResNet-50 as a size and cost comparison.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
