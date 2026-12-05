---
id: sandler2018mobilenetv2
title: "MobileNetV2: Inverted Residuals and Linear Bottlenecks"
authors: [Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen]
year: 2018
venue: CVPR 2018 (arXiv v4 read)
url: https://arxiv.org/abs/1801.04381
arxiv: 1801.04381
doi:
pdf_sha256: 1f4c30fa6b938c0b7a4d82bc274077dbece70e7cd553a69f591eba7482b51736
tags: [convolutional-network, mobilenet, inverted-residual, depthwise-separable-convolution, efficient-architecture, on-device, latency, object-detection, segmentation]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# MobileNetV2: Inverted Residuals and Linear Bottlenecks

<!-- Copy read: arXiv v4 (14 pages: main text pp. 1-8, references pp. 9-11, appendices A-B pp.
11-14). Licence: arXiv's non-exclusive distribution licence (abstract page); the note paraphrases
and copies no figures. -->

## TL;DR

Inverted residual block with a linear bottleneck (expand 1×1, depthwise 3×3, linear 1×1 project,
shortcut between the thin ends): 72.0% ImageNet top-1 at 300M mult-adds, 3.4M parameters and 75 ms
on one Pixel 1 big core, against MobileNetV1's 70.6%, 575M and 113 ms.

## Problem

Accurate networks need more compute and memory than mobile devices have. The paper builds on
MobileNetV1 ([[howard2017mobilenets]]) and wants better accuracy with fewer operations and less
inference memory, using only standard operators (Sec. 1, p. 1, Sec. 2, p. 2).

## Method

- Depthwise separable convolution on an `h×w×d_i` input with `d_j` outputs and `k×k` kernel costs
  `h·w·d_i·(k² + d_j)` against `h·w·d_i·d_j·k²` standard (Eq. 1, Sec. 3.1, p. 2).
- Bottleneck block (Table 1, p. 4): from `k` channels, a 1×1 convolution with ReLU6 expands to
  `tk` (`t` is the expansion factor); a 3×3 depthwise convolution with ReLU6 and stride `s` filters
  them; a 1×1 convolution with no activation (the "linear bottleneck") projects to `k'`.
- Inverted residual: the shortcut joins the thin bottleneck tensors, not the wide ones as in
  ResNet's block ([[he2016deep]]), to help gradient flow (Sec. 3.3, p. 3, p. 4, Fig. 3).
  The stride-2 block has no shortcut (Fig. 4d, p. 5).
- Cost of a block with `d'` input channels, `d''` output channels, expansion `t`:
  `h·w·d'·t·(d' + k² + d'')` mult-adds (Sec. 3.3, p. 4). Weights, by the reader's derivation
  without biases or batchnorm: `d'·td' + k²·td' + td'·d''`.
- Why linear (Sec. 3.2, p. 2, p. 3): the information in a layer is assumed to lie on a
  low-dimensional "manifold of interest"; ReLU loses information in the channels it zeroes, and
  keeps it only if the input lies in a low-dimensional subspace of a larger space. So the narrow
  layers get no nonlinearity and the expansion supplies it.
- Reading of the block: the bottleneck widths set capacity, the expanded transformation sets
  expressiveness, and the two can be chosen separately (Sec. 3.4, p. 4).
- Architecture (Table 2, p. 5), rows as `t, channels c, repeats n, first stride s`, after a 3×3
  stride-2 convolution with 32 filters at 224×224×3: (1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2),
  (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1); then 1×1 convolution to 1280, 7×7
  average pooling and a 1×1 classifier. All spatial kernels are 3×3, with dropout and batchnorm.
- Knobs: width multiplier 0.35 to 1.4 and input resolution 96 to 224. Below 1, the multiplier
  applies to every layer except the last convolution (Sec. 4, p. 4).
- Memory-efficient inference: treating a whole block as one operation, peak memory is set by the
  bottleneck tensors, and the inner tensor can be computed in `t` splits (Eq. 2, Sec. 5.1, p. 6).
- SSDLite: SSD with its prediction layers' convolutions replaced by separable ones (Sec. 6.2,
  p. 7). Mobile DeepLabv3: segmentation heads on the second-last feature map, optionally without
  the ASPP module (Sec. 6.3, p. 7, p. 8).

## Assumptions

- A1: The networks are convolutional, built from depthwise separable and 1×1 convolutions
  (Sec. 3.1, p. 2)
- A2: A layer's information of interest lies in a low-dimensional subspace of its activation space
  (Sec. 3.2, p. 2, p. 3)
- A3: The nonlinearity is ReLU or ReLU6 (Sec. 3.2, p. 2, Sec. 4, p. 4)
- A4: Accuracy comes from supervised training on the named vision benchmark (reader's inference,
  Sec. 6, p. 6)
- A5: ImageNet latency is for TensorFlow Lite on a single large core of a Google Pixel 1 phone
  (Table 4, p. 7)
- A6: The inner transformation is per-channel, and the block's inner size is large relative to its
  input and output (Sec. 5.1, p. 6)
- A7: The weight matrix of an expansion has a sign-symmetric density that gives measure-zero sets
  zero probability, as at random initialisation (Thm. 1, App. A, p. 12)
- A8: Detection latency is for an internal version of the TensorFlow Lite engine on the large core of
  a Google Pixel 1 phone (Table 6, p. 7)

## Claims

- C1: A 3×3 depthwise separable convolution costs 8 to 9 times less than a standard one at a small
  loss in accuracy [A1] (Sec. 3.1, p. 2)
- C2: A nonlinearity in the narrow layers destroys information; linear bottlenecks improve ImageNet
  accuracy over ReLU6 in the bottleneck [A2, A3, A4] (Sec. 3.2, p. 3, Sec. 6.4, p. 8, Fig. 6a, p. 6)
- C3: Shortcuts between bottlenecks do better than shortcuts between expanded layers (and than no
  residual), and the inverted design is considerably more memory-efficient [A4, A6]
  (Sec. 3.3, p. 4, Sec. 6.4, p. 8, Fig. 6b, p. 6)
- C4: Expansion factors between 5 and 10 give nearly identical performance curves; smaller networks
  do better with slightly smaller factors, larger ones with larger [A4] (Sec. 4, p. 4)
- C5: Applying a width multiplier below 1 to all layers but the last convolution improves the small
  models [A4] (Sec. 4, p. 4)
- C6: The base model (width 1, 224×224) costs 300M mult-adds with 3.4M parameters; widths 0.35-1.4
  and resolutions 96-224 span "7" to 585M mult-adds and 1.7M to 6.9M parameters [] (Sec. 4, p. 4)
- C7: ImageNet top-1 / parameters / mult-adds / latency: MobileNetV1 70.6 / 4.2M / 575M / 113 ms;
  NASNet-A 74.0 / 5.3M / 564M / 183 ms; MobileNetV2 72.0 / 3.4M / 300M / 75 ms; MobileNetV2 (1.4)
  74.7 / 6.9M / 585M / 143 ms [A4, A5] (Table 4, p. 7)
- C8: ShuffleNet (1.5) reaches 71.5% with 3.4M parameters and 292M mult-adds, ShuffleNet (x2) 73.7%
  with 5.4M and 524M; no latency, as TensorFlow Lite lacked efficient group convolutions and shuffling
  [A4] (Table 4, p. 7)
- C9: Across resolutions and width multipliers, MobileNetV2 improves on the state of the art over a
  wide range of ImageNet operating points, against MobileNetV1, ShuffleNet and NASNet [A4]
  (Fig. 5, p. 6, Sec. 7, p. 8)
- C10: Peak materialised activation memory with 16-bit floats, in the caption's "Kb": 400 Kb (about
  400 KB: 112×112×16 at 2 bytes) for MobileNetV2, 1600 Kb for MobileNetV1 and 600 Kb for ShuffleNet
  (2x, g=3) [A6] (Table 3, p. 5)
- C11: Computing the expanded tensor in `t` splits leaves mult-adds unchanged and cuts memory, but
  many small matrix multiplications run slower through cache misses; `t` of 2 to 5 helps most
  [A6] (Sec. 5.1, p. 6)
- C12: For 80 classes with a MobileNetV2 backbone, SSDLite needs 2.1M parameters and 0.35B mult-adds
  against SSD's 14.8M and 1.25B [A1] (Table 5, p. 7)
- C13: COCO test-dev, mAP / parameters / mult-adds / latency: MobileNetV1+SSDLite 22.2 / 5.1M /
  1.3B / 270 ms and MobileNetV2+SSDLite 22.1 / 4.3M / 0.8B / 200 ms, both timed at 320×320 input;
  YOLOv2 21.6 / 50.7M / 17.5B, SSD300 23.2 / 36.1M / 35.2B and SSD512 26.8 / 36.1M / 99.5B, taken
  from ref. 35, without latency [A4, A8] (Table 6, p. 7, Sec. 6.2, p. 7)
- C14: MobileNetV2+SSDLite uses 20 times less computation and 10 times fewer parameters than YOLOv2
  while scoring higher on COCO [A4] (Sec. 6.2, p. 7, Sec. 7, p. 8, Table 6, p. 7)
- C15: On PASCAL VOC 2012 validation, heads on MobileNetV2's second-last feature map (320 channels,
  not 1280) match MobileNetV1's accuracy at about 2.5 times fewer operations: 75.70 mIOU / 5.8B
  against 75.29 / 14.25B at output stride 16 [A4] (Table 7, p. 8, Sec. 6.3, p. 8)
- C16: Removing the ASPP module and using output stride 16 without multi-scale or flipping gives
  75.32 mIOU at 2.11M parameters and 2.75B mult-adds; multi-scale and flipped inference and output
  stride 8 cost far more, unsuited to on-device use [A4] (Table 7, p. 8, Sec. 6.3, p. 8)
- C17: `ReLU(Bx)`, `B` an `m×n` matrix, is invertible at `x0` exactly when the output has at least
  `n` non-zero values whose rows of `B` include `n` linearly independent ones [A3]
  (Lemma 2, App. A, p. 12)
- C18: With a large expansion (`m` much larger than `n`), random `ReLU(Bx)` is nonlinear yet
  preserves the input's information with high probability [A3, A7] (Thm. 1, App. A, p. 12, p. 13)
- C19: In MobileNetV2 the share of positive channels averages about half; after training its spread
  grows, with all but two layers still above the 1/6 invertibility threshold [A3, A4]
  (App. A, p. 12, Fig. 7, p. 13)

## Implementation notes

- ImageNet training: TensorFlow RMSProp with decay and momentum 0.9, batchnorm after every layer,
  weight decay 0.00004, initial learning rate 0.045 decayed by 0.98 per epoch, 16 asynchronous GPU
  workers, batch size 96 (source: Sec. 6.1, p. 6)
- Number of training epochs is not stated; Fig. 6's curves run to 7 million steps (source: Fig. 6,
  p. 6)
- The shortcut applies only at stride 1 with equal input and output channels (source: Fig. 4d, p. 5
  for the stride; the channel condition is an assumption, needed for the addition)
- Batch size, numeric precision (float or quantised) and thread settings beyond the single core are
  not stated for the timings of Tables 4 and 6, and Table 4 does not print the input resolution next
  to them (224×224 is implied); all latencies are measured, all mult-adds counted (source: Table 4,
  Table 6, p. 7)
- Detection: SSDLite's first layer attaches to the expansion of layer 15 (output stride 16), the
  rest to the last layer (stride 32); trained on COCO trainval35k with the TensorFlow Object
  Detection API (source: Sec. 6.2, p. 7, Table 6, p. 7)
- Segmentation models are pretrained on COCO; PASCAL inputs are 512×512 (source: Table 7, p. 8)
- Official code: TensorFlow-Slim `research/slim/nets/mobilenet`, not read here (source: ref. 4,
  p. 9, Sec. 1, p. 1)

## Limitations / open questions

- Sec. 3.2 says nonlinear bottlenecks hurt "by several percent"; Fig. 6a's curves differ by well
  under 1 point at 7M steps (about 71.0 against 70.4, read from the figure) (p. 3, p. 6). The
  paper also notes the loss is weaker with shortcuts (footnote 3, p. 3).
- Sec. 4 says 19 residual bottleneck layers; Table 2's repeats sum to 17 (p. 4, p. 5).
- The low end of C6 is printed as "7 multiply adds"; Fig. 5's cheapest point is near 12M (p. 4,
  p. 6).
- The text calls MobileNetV2+SSDLite the most accurate of the three mobile or real-time models
  compared, but MobileNetV1+SSDLite is 22.2 against its 22.1 (Table 6, p. 7).
- Thm. 1 gives the collapsed volume as `V - N·V/2^m`, while the text after the proof calls
  `N/2^m` the collapsed fraction; the two read as opposites (p. 12, p. 13).
- The linear-bottleneck argument rests on A2, which the paper motivates but does not measure.
- MobileNetV1's cost is 575M mult-adds here (Table 4, p. 7) and 569M in its own paper
  ([[howard2017mobilenets#C2]]).
- Fig. 5 and Fig. 6 are plots without numbers; no table gives accuracy per width and resolution.
- Open question (reader's arithmetic on Table 4): 75 ms is about 13 frames per second, against a
  16.7 ms budget at 60 Hz, on that phone's CPU at 224×224. GPU or NPU timings are not given.
- Open question (reader's arithmetic on Table 4): mult-adds do not predict latency well across
  architectures: NASNet-A and MobileNetV1 differ by 2% in mult-adds and 1.6 times in latency, and
  MobileNetV2 halves V1's mult-adds but takes only a third off its latency.

## Related

- extends [[howard2017mobilenets]]: adds expansion, a linear projection and shortcuts to the
  depthwise separable block, and keeps its width and resolution multipliers.
- uses [[he2016deep]]: residual shortcuts, moved to the bottleneck ends.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
