---
id: zhang2018shufflenet
title: "ShuffleNet: An Extremely Efficient Convolutional Neural Network for Mobile Devices"
authors: [Xiangyu Zhang, Xinyu Zhou, Mengxiao Lin, Jian Sun]
year: 2018
venue: CVPR 2018
url: https://arxiv.org/abs/1707.01083
arxiv: 1707.01083
doi:
pdf_sha256: c89e3622503aab352f883320e4e27dba2ff586a1dd1d1bf36bf84318d813f95b
tags: [convolutional-network, group-convolution, channel-shuffle, depthwise-separable-convolution, efficient-architecture, image-classification, object-detection, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# ShuffleNet: An Extremely Efficient Convolutional Neural Network for Mobile Devices

<!-- Copy read: arXiv v2 (9 pages, no appendix; references pp. 8-9). Licence: arXiv's non-exclusive
distribution licence 1.0 (abstract page); the note paraphrases and copies no figures. -->

## TL;DR

A 10-150 MFLOP CNN using group 1×1 convolutions plus a channel shuffle, so it can afford more
channels: 41.6% ImageNet top-1 error at 38 MFLOPs against MobileNet's 49.4% at 41. On one thread of
a Snapdragon 820 it runs about 13× faster than AlexNet at comparable accuracy.

## Problem

In very small networks (tens to hundreds of MFLOPs), the dense 1×1 convolutions of units such as
Xception and ResNeXt take much of the budget (93.4% of a ResNeXt unit's multiply-adds at
cardinality 32), leaving too few channels (Sec. 1, p. 1, Sec. 3.1, p. 2).

## Method

- Grouped 1×1 convolutions cut cost, but stacked group convolutions stop information crossing
  groups. Channel shuffle fixes it: with g groups of n output channels, reshape to (g, n),
  transpose, flatten; it is differentiable (Sec. 3.1, Fig. 1, pp. 2-3).
- Unit: a residual bottleneck of 1×1 group conv, shuffle, 3×3 depthwise conv, 1×1 group conv; no
  second shuffle; BN as usual, no ReLU after the depthwise conv. Stride-2 unit: 3×3 average pool
  (stride 2) on the shortcut and concatenation instead of addition (Sec. 3.2, Fig. 2, p. 3).
- FLOPs for a c×h×w input with m bottleneck channels: ResNet `hw(2cm+9m²)`, ResNeXt
  `hw(2cm+9m²/g)`, ShuffleNet `hw(2cm/g+9m)` (Sec. 3.2, p. 3).
- Depthwise convolution is used only on the bottleneck maps, because it is hard to run efficiently
  on low-power devices despite its low FLOPs (Sec. 3.2, p. 4).
- Network: 3×3 conv with 24 channels (stride 2), 3×3 max pool (stride 2), stages 2-4 with 4, 8 and
  4 units (first of each stride 2), global pool, 1000-way FC. Bottleneck channels are 1/4 of the
  output; stage 2's first 1×1 conv is not grouped. A "s×" model scales filter counts by s, for
  about s² the cost (Sec. 3.3, Table 1, p. 4).

Table 1 (p. 4), stage 2 / 3 / 4 output channels and FLOPs by group count g: g=1 144/288/576,
143M; g=2 200/400/800, 140M; g=3 240/480/960, 137M; g=4 272/544/1088, 133M; g=8 384/768/1536,
137M.

Training protocol (Sec. 4, pp. 4-5), the ImageNet 2012 recipe for all models compared:
- the settings of ResNeXt (the paper's ref. [40]), except weight decay 4e-5 (not 1e-4), a linear
  learning-rate decay from 0.5 to 0, and slightly less aggressive scale augmentation, because
  small networks tend to underfit;
- batch 1024, 3×10^5 iterations, 4 GPUs, 1 to 2 days per model;
- evaluation: single-crop top-1, a 224×224 centre crop from a "256×" input image.

Device timing: one Qualcomm Snapdragon 820, single thread, inputs 224×224, 480×640 and 720×1280
(Sec. 4.5, Table 8, pp. 7-8).

Table 8 (p. 7): top-1 error, FLOPs, then ms at 224×224 / 480×640 / 720×1280:

| Model | err. | FLOPs | 224 | 480×640 | 720×1280 |
|---|---|---|---|---|---|
| ShuffleNet 0.5× (g=3) | 43.2 | 38M | 15.2 | 87.4 | 260.1 |
| ShuffleNet 1× (g=3) | 32.6 | 140M | 37.8 | 222.2 | 684.5 |
| ShuffleNet 2× (g=3) | 26.3 | 524M | 108.8 | 617.0 | 1857.6 |
| AlexNet | 42.8 | 720M | 184.0 | 1156.7 | 3633.9 |
| 1.0 MobileNet-224 | 29.4 | 569M | 110.0 | 612.0 | 1879.2 |

## Assumptions

- A1: the task is ImageNet 2012 classification at 224×224, trained from scratch with the Sec. 4
  recipe (Sec. 4, pp. 4-5)
- A2: the compute budget is small, about 10-600 MFLOPs (Abstract, Table 5, p. 1, p. 6)
- A3: speed is that of the authors' implementation on one thread of a Snapdragon 820
  (Sec. 4.5, Table 8, p. 7)
- A4: compared structures share the Table 1 layout, with channel counts set to equal FLOPs
  (Sec. 4.2, p. 5)
- A5: speed is on mobile devices whose processor, engine, threads and input size are not stated
  (Sec. 4.3, p. 7)

## Claims

- C1: models with pointwise group convolution (g>1) are consistently better than g=1 at equal
  FLOPs; the best g gains 1.2 points at 1× (140 MFLOPs), 3.5 at 0.5× (38) and 4.4 at 0.25× (13)
  [A1, A2, A4] (Sec. 4.1.1, Table 2, p. 4, p. 5)
- C2: more groups do not always help: some models saturate or get worse at large g (0.5×: 41.6%
  at g=4, 42.3% at g=8), while the smallest keep improving
  [A1, A2, A4] (Sec. 4.1.1, Table 2, pp. 4-5)
- C3: channel shuffle lowers error at all three scales for g=3 and g=8, by 1.9/5.2 points at 1×,
  2.5/5.8 at 0.5× and 1.3/3.8 at 0.25× [A1, A2] (Sec. 4.1.2, Table 3, p. 5)
- C4: at 140/38/13 MFLOPs ShuffleNet's error (32.4/41.6/52.7%) is below ResNet (37.3/48.8/63.7),
  Xception-like (33.6/45.1/57.1) and ResNeXt (33.3/46.0/65.2) units; VGG-like gets 50.7 at 140
  [A1, A2, A4] (Sec. 4.2, Table 4, pp. 5-6)
- C5: against MobileNet, ShuffleNet has lower error at every level: 26.3% at 524 MFLOPs vs 29.4 at
  569; 28.5 at 292 vs 31.6 at 325; 32.4 at 140 vs 36.3 at 149; 41.6 at 38 vs 49.4 at 41
  [A1, A2] (Sec. 4.3, Table 5, p. 6)
- C6: a 26-layer ShuffleNet 0.5× (half the stage 2-4 units, g=3) still beats 0.25× MobileNet
  (42.8% at 40 MFLOPs vs 49.4 at 41), so the gain comes from the structure more than from depth
  [A1, A2] (Sec. 4.3, Table 5, pp. 6-7)
- C7: ShuffleNet is far cheaper at similar or better error: 2× has 26.3% at 524 MFLOPs vs VGG-16
  28.5% at 15300; 0.5× has 41.6% at 38 vs AlexNet 42.8% at 720
  [A1, A2] (Sec. 4.3, Table 6, p. 7)
- C8: adding SE modules to ShuffleNet 2× lowers error from 26.3% to 24.7% for 524 to 527 MFLOPs
  [A1, A2] (Sec. 4.3, Table 5, pp. 6-7)
- C9: ShuffleNets with SE are usually 25-40% slower than plain ShuffleNets on mobile devices
  despite the negligible FLOP increase [A5] (Sec. 4.3, p. 7)
- C10: as a Faster R-CNN backbone on COCO minival, ShuffleNet 2× gets mAP 18.7% (300×) and 25.0%
  (600×) against MobileNet's reported 16.4% and 19.8%; ShuffleNet 1× at about 4× less compute
  matches MobileNet's 19.8% at 600× [A2] (Sec. 4.4, Table 7, p. 7, p. 8)
- C11: larger group counts (4 or 8) give better accuracy but are slower in the authors'
  implementation; g=3 is usually a good accuracy/time trade-off [A1, A3] (Sec. 4.5, p. 8)
- C12: because of memory access and other overheads, each 4× cut in theoretical complexity usually
  gives only about 2.6× actual speedup [A3] (Sec. 4.5, p. 8)
- C13: ShuffleNet 0.5× is about 13× faster than AlexNet in measured time at comparable accuracy
  (theoretical 18×) on the ARM device [A1, A3] (Sec. 4.5, Table 8, p. 7, p. 8)

## Implementation notes

- The rest of the recipe (momentum, initialisation, flips, colour augmentation) is ResNeXt's, and
  the exact "less aggressive" scale range is not given (source: Sec. 4, pp. 4-5).
- Whether weight decay applies to depthwise weights and BN parameters is not stated
  (source: assumption: absent from Sec. 4).
- The inference engine, numeric precision, core used and repetitions behind Table 8 are not stated
  (source: Sec. 4.5, p. 8).
- No GPU, NPU or DSP timing on the phone processor is reported (source: Table 8).
- Table 7's detection setup: Faster R-CNN in the public Caffe code with default settings, trained
  on COCO train+val minus 5000 minival images (source: Sec. 4.4, p. 7).

## Limitations / open questions

- Larger g is less efficient in the authors' implementation (Sec. 4.5, p. 8).
- The 13× speedup is not uniform: from Table 8, AlexNet / 0.5× is 12.1 at 224×224, 13.2 at
  480×640 and 14.0 at 720×1280; the timed 0.5× model is g=3 (43.2% error, 0.4 points worse than
  AlexNet), not the g=4 model (41.6%) of Table 6 (reader's computation; Table 6, Table 8, p. 7).
- The 25-40% SE slowdown has no table: models, input size and conditions are not given
  (Sec. 4.3, p. 7).
- Open question: how do group convolution and shuffle run on phone GPUs and NPUs?

## Related

- uses [[he2016deep]]: the bottleneck residual unit the ShuffleNet unit is built from.
- related [[howard2017mobilenets]]: main baseline, in accuracy, detection and device time.
- related [[krizhevsky2012imagenet]]: origin of group convolution and the speed baseline.
- related [[simonyan2015very]]: VGG-like unit and VGG-16 comparison.
- Hu et al. 2018 (Squeeze-and-Excitation, hu2018squeeze): its SE modules are tested here; that
  note links back to this one.
- related [[ma2018shufflenet]]: ShuffleNet V2, the successor.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
