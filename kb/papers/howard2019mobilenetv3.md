---
id: howard2019mobilenetv3
title: "Searching for MobileNetV3"
authors: [Andrew Howard, Mark Sandler, Grace Chu, Liang-Chieh Chen, Bo Chen, Mingxing Tan, Weijun Wang, Yukun Zhu, Ruoming Pang, Vijay Vasudevan, Quoc V. Le, Hartwig Adam]
year: 2019
venue: ICCV 2019 (arXiv v5 read)
url: https://arxiv.org/abs/1905.02244
arxiv: 1905.02244
doi:
pdf_sha256: 12bd89cf0d8309bf130b77bda626c495e4bceea0acfcc4f571d0828e6f62c78f
tags: [convolutional-network, mobilenet, neural-architecture-search, efficient-architecture, on-device, latency, quantization, squeeze-and-excitation, object-detection, segmentation]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Searching for MobileNetV3

<!-- Copy read: arXiv v5 (11 pages: main text pp. 1-8, references pp. 9-11, appendix A with
Table 9 on p. 11). Licence: arXiv's non-exclusive distribution licence (abstract page); the note
paraphrases and copies no figures. -->

## TL;DR

Phone-CPU architecture search (block-wise NAS plus layer-wise NetAdapt), cheaper first and last
layers and h-swish. On one Pixel 1 core: V3-Large 75.2% ImageNet top-1 at 51 ms, V3-Small 67.4% at
15.8 ms; Table 9 goes down to 4.4 ms at 51.7%.

## Problem

Get the best accuracy for a given latency on mobile phone CPUs, for classification, detection and
segmentation, by combining automated search with hand design (Sec. 1, p. 2).

## Method

- Blocks: MobileNetV2's inverted residual with linear bottleneck ([[sandler2018mobilenetv2]]; 1×1
  expand, depthwise, 1×1 project, shortcut only when input and output channels match), optionally
  with squeeze-and-excitation (SE) after the depthwise filter, on the expanded tensor
  (Sec. 3, p. 2, Fig. 4, p. 3).
- Search step 1, platform-aware NAS as in MnasNet ([[tan2019mnasnet]]) for the block structure,
  reward `ACC(m)·[LAT(m)/TAR]^w`. Large reuses MnasNet-A1 as its seed; Small is searched anew with
  `w = -0.15` instead of -0.07, as accuracy changes more steeply with latency for small models
  (Sec. 4.1, p. 3).
- Search step 2, NetAdapt, per layer: from the seed, propose changes that cut latency by at least
  `δ = 0.01|L|` (`L` the seed's latency), fine-tune each for `T = 10000` steps, keep the one
  maximising `ΔAcc / |Δlatency|`, repeat until the target latency, then train from scratch.
  Proposals shrink an expansion layer, or all bottlenecks of one size together
  (Sec. 4.2, p. 3, p. 4).
- Last stage: the final 1×1 expansion moves after global average pooling, so it runs at 1×1 rather
  than 7×7, and the preceding projection and filtering layers go (Sec. 5.1, p. 4, Fig. 5).
- First layer: 16 filters instead of 32, with h-swish (Sec. 5.1, p. 4).
- Hard sigmoid `ReLU6(x+3)/6` and h-swish `x·ReLU6(x+3)/6` replace sigmoid and swish
  (`x·σ(x)`); h-swish is used only in the second half of the network (Sec. 5.2, p. 4, p. 5).
- SE bottleneck fixed at 1/4 of the expansion channels (Sec. 5.3, p. 5).
- Architectures: Tables 1 (Large) and 2 (Small), p. 5, list input size, kernel (3×3 or 5×5),
  expansion size, output channels, SE, nonlinearity and stride per layer.
- Segmentation head LR-ASPP: a 1×1 branch gated by a large-kernel, large-stride pooled branch,
  plus a low-level skip connection (Sec. 6.4, p. 7, Fig. 10).

## Assumptions

- A1: ImageNet latency is floating point on a single large core of a Google Pixel phone (Pixel 1
  unless named), TFLite Benchmark Tool, single thread, batch size 1
  (Sec. 6.1.2, p. 6, Table 3, p. 6)
- A2: Quantized results use a single large core of the named Pixel phone (Table 4, p. 6)
- A3: Accuracy comes from supervised training on the named vision benchmark
  (reader's inference, Sec. 6.1, p. 5)
- A4: The runtime has an optimized atomic h-swish operator, as the authors added to TensorFlow Lite
  (Sec. 6.1.2, p. 6)
- A5: Detection uses the networks as SSDLite backbones on COCO (Sec. 6.3, p. 7)
- A6: Segmentation is on Cityscapes fine annotations, from scratch, single-scale, timed in floating
  point on one large core of a Pixel 3 (Sec. 6.4, p. 8, Table 7, p. 8)
- A7: Detection latency is on a single large phone core, single thread, run through the TFLite
  Benchmark Tool; the Pixel model and input resolution are not stated (Sec. 6.1.2, p. 6,
  Table 6, p. 7)

## Claims

- C1: Float, top-1 / MAdds (M) / params / ms on Pixel 1, 2, 3: V3-Large 1.0 75.2 / 219 / 5.4M / 51,
  61, 44; V3-Large 0.75 73.3 / 155 / 4.0M / 39, 46, 40; MnasNet-A1 75.2 / 315 / 3.9M / 71, 86, 61;
  Proxyless 74.6 / 320 / 4.0M / 72, 84, 60; V2 1.0 72.0 / 300 / 3.4M / 64, 76, 56
  [A1, A3, A4] (Table 3, p. 6)
- C2: Float, same columns: V3-Small 1.0 67.4 / 56 / 2.5M / 15.8, 19.4, 14.4; V3-Small 0.75 65.4 /
  44 / 2.0M / 12.8, 15.6, 11.7; Mnas-small 64.9 / 65.1 / 1.9M / 20.3, 24.2, 17.2; V2 0.35 60.8 /
  59.2 / 1.6M / 16.6, 19.6, 13.9 [A1, A3, A4] (Table 3, p. 6)
- C3: Against MobileNetV2, V3-Large is 3.2 points more accurate at 20% lower latency, and V3-Small
  6.6 points more accurate than a V2 of comparable latency [A1, A3, A4]
  (Abstract, p. 1, Table 3, p. 6)
- C4: Quantized, top-1 / ms on Pixel 1, 2, 3: V3-Large 73.8 / 44, 42.5, 31.7; V2 1.0 70.9 / 52,
  48.3, 37.0; V3-Small 64.9 / 15.5, 14.9, 10.7; V2 0.35 57.2 / 16.7, 15.6, 11.9
  [A2, A3] (Table 4, p. 6)
- C5: V3-Large at 224, widths 1.25 / 1.0 / 0.75 / 0.5 / 0.35: top-1 76.6 / 75.2 / 73.3 / 68.8 /
  64.2, MAdds 356 / 217 / 155 / 69 / 40M, Pixel 1 ms 77.0 / 51.2 / 39.8 / 21.7 / 15.1
  [A1, A3, A4] (Table 9, p. 11)
- C6: V3-Large at width 1.0, inputs 256 / 192 / 160 / 128 / 96: top-1 76.0 / 73.7 / 71.7 / 68.4 /
  63.3, MAdds 282 / 160 / 112 / 73 / 43M, ms 65.6 / 38.0 / 27.8 / 17.8 / 12.5
  [A1, A3, A4] (Table 9, p. 11)
- C7: V3-Small at 224, widths 1.25 / 1.0 / 0.75 / 0.5 / 0.35: top-1 70.4 / 67.5 / 65.4 / 58.0 /
  49.8, MAdds 91 / 57 / 44 / 21 / 12M, ms 23.6 / 15.8 / 12.8 / 7.7 / 5.7
  [A1, A3, A4] (Table 9, p. 11)
- C8: V3-Small at width 1.0, inputs 256 / 160 / 128 / 96: top-1 68.5 / 62.8 / 57.3 / 51.7, MAdds
  74 / 30 / 20 / 12M, ms 20.0 / 8.6 / 5.8 / 4.4 [A1, A3, A4] (Table 9, p. 11)
- C9: Lowering input resolution trades accuracy for latency better than lowering the width
  multiplier, though some tasks fix the resolution [A1, A3] (Sec. 6.2, p. 6, Fig. 7, p. 6)
- C10: V3-Small beats V3-Large scaled by multiplier to the same latency by nearly 3 points
  [A1, A3] (Sec. 6.2, p. 6, Fig. 7, p. 6)
- C11: The efficient last stage saves 7 ms (11% of run time) and 30M MAdds with almost no accuracy
  loss [A1, A3] (Sec. 5.1, p. 4)
- C12: 16 first-layer filters with h-swish match the accuracy of 32 with ReLU or swish and save
  2 ms and 10M MAdds [A1, A3, A4] (Sec. 5.1, p. 4)
- C13: V3-Large 1.0, top-1 / Pixel 1 ms optimized / ms without optimized h-swish: as designed 75.2 /
  51.4 / 57.5; all ReLU 74.5 / 50.5 / 50.5; h-swish from 16 channels 75.4 / 53.5 / 68.9; from 112
  channels 75.0 / 51 / 54.4 [A1, A3] (Table 5, p. 6)
- C14: The hard versions of sigmoid and swish show no discernible accuracy difference from the
  smooth ones [A3] (Sec. 5.2, p. 4)
- C15: Setting every SE bottleneck to 1/4 of the expansion raises accuracy with a modest parameter
  increase and no discernible latency cost [A1, A3] (Sec. 5.3, p. 5)
- C16: SSDLite on COCO test, mAP / ms / params (M) / MAdds (B): V1 22.2 / 228 / 5.1 / 1.3; V2 22.1 /
  162 / 4.3 / 0.80; MnasNet 23.0 / 174 / 4.88 / 0.84; V3 22.0 / 137 / 4.97 / 0.62; V3 with halved
  C4-C5 channels 22.0 / 119 / 3.22 / 0.51 [A3, A5, A7] (Table 6, p. 7)
- C17: Small backbones, same columns: V2 0.35 13.7 / 66 / 0.93 / 0.16; V2 0.5 16.6 / 79 / 1.54 /
  0.27; MnasNet 0.35 15.6 / 68 / 1.02 / 0.18; MnasNet 0.5 18.5 / 85 / 1.68 / 0.29; V3-Small 16.0 /
  52 / 2.49 / 0.21; V3-Small halved 16.1 / 43 / 1.77 / 0.16 [A3, A5, A7] (Table 6, p. 7)
- C18: Halving the channels between C4 and C5 cuts detection latency by about 15% with no mAP loss
  [A3, A5, A7] (Sec. 6.3, p. 7, p. 8)
- C19: Cityscapes val, all with the last block's filters halved (RF2) and LR-ASPP with 128 filters,
  mIOU / MAdds / Pixel 3 time at 1024×2048 and 512×1024: V3 72.36 / 9.74B / 2.47 s, 657 ms; V2
  72.74 / 12.57B / 2.89 s, 766 ms; V3-Small 68.38 / 2.90B / 1.21 s, 327 ms; V2 0.5 68.57 / 4.00B /
  1.59 s, 415 ms; V2 0.35 66.83 / 2.54B / 1.27 s, 354 ms [A3, A6] (Table 7, p. 8)
- C20: LR-ASPP is slightly faster than R-ASPP and scores higher (V2 backbone 72.97 / 786 ms against
  72.56 / 793 ms; V3 72.37 / 659 ms against 71.91 / 668 ms) [A3, A6] (Sec. 6.4, p. 8, Table 7, p. 8)

## Implementation notes

- ImageNet training: 4x4 TPU pod, TensorFlow RMSProp with momentum 0.9, initial learning rate 0.1,
  batch 4096, "decay rate of 0.01 every 3 epochs", dropout 0.8, L2 weight decay 1e-5, Inception
  preprocessing, EMA decay 0.9999, batchnorm average decay 0.99 (source: Sec. 6.1.1, p. 5, p. 6)
- Number of training epochs is not stated (source: Sec. 6.1.1, p. 5)
- Quantization scheme and bit width for Table 4 are not stated (source: Table 4, p. 6)
- Detection: SSDLite's first layer attaches to C4 (expansion of bottleneck 13 in Large, 9 in
  Small), the second to C5 (before pooling) (source: Sec. 6.3, p. 7)
- Table 6 states no Pixel model, input resolution or precision for its latencies; single large
  core and single thread follow from "all our measurements" (source: Sec. 6.1.2, p. 6, Table 6,
  p. 7)
- An authors' code or checkpoint URL is not given in the PDF; the models are said to be for release
  (source: Abstract, p. 1)

## Limitations / open questions

- Multi-core latency is not reported; the authors find that setup not very practical for mobile
  applications (Sec. 6.1.2, p. 6). No GPU or accelerator timings are given.
- How to best blend automatic search with human design is left open (Sec. 7, p. 8).
- The arXiv listing's abstract gives other figures (15% less latency, 4.6 points for Small) than
  the v5 PDF read here (20%, 6.6 points); the PDF's match Table 3 (p. 1, p. 6).
- Table 3 and Table 9 differ slightly for the same models: Large 219 against 217M MAdds, Small 56
  against 57M and 67.4 against 67.5% (p. 6, p. 11).
- The abstract says LR-ASPP on V3-Large is 34% faster than V2 with R-ASPP; at half resolution
  Table 7 gives 657 ms against 1.02 s (row 1) or 793 ms (row 2), 36% or 17% less time
  (reader's arithmetic) (p. 1, p. 8).
- The detection text says V3-Large is 27% faster than V2 with channel reduction (119 against
  162 ms); without it, 137 ms (p. 7).
- Fig. 9 (read from the plot, approximate) builds V3-Large up from MnasNet-A1 at about 72 ms: SE/4
  raises accuracy at the same latency, h-swish adds more, NetAdapt then the compact layers bring
  latency to about 51 ms (p. 7).
- Open question (reader's arithmetic on Table 9): at 60 Hz (16.7 ms) on one Pixel 1 core, the
  most accurate listed fits are V3-Small 1.0 at 224 (67.5%, 15.8 ms), then V3-Large 0.35 at 224
  (64.2%, 15.1 ms); pre-processing and the rest of the frame are not counted.

## Related

- extends [[sandler2018mobilenetv2]]: keeps its block and adds SE, h-swish and searched widths.
- uses [[tan2019mnasnet]]: its NAS method, search space and MnasNet-A1 as the Large seed.
- related [[howard2017mobilenets]]: the depthwise separable convolution and the first MobileNet.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
