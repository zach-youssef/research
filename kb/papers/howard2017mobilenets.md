---
id: howard2017mobilenets
title: "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications"
authors: [Andrew G. Howard, Menglong Zhu, Bo Chen, Dmitry Kalenichenko, Weijun Wang, Tobias Weyand, Marco Andreetto, Hartwig Adam]
year: 2017
venue: arXiv preprint
url: https://arxiv.org/abs/1704.04861
arxiv: 1704.04861
doi:
pdf_sha256: 9fd87b02ecc96c1ecf2b8c2166faf969a2acb187ab3e1e9333b26d226387ff55
tags: [convolutional-network, mobilenet, depthwise-separable-convolution, efficient-architecture, image-classification, object-detection, distillation, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications

<!-- Copy read: arXiv v1 (9 pages, no appendix). Licence: arXiv's non-exclusive distribution
licence (abstract page); the note paraphrases and copies no figures. -->

## TL;DR

A small CNN built from depthwise separable convolutions, shrunk by a width and a resolution
multiplier: 70.6% ImageNet top-1 at 569M mult-adds and 4.2M parameters, 1.1 points below the same
net with full convolutions at 8.6 times the compute. No latency is measured.

## Problem

CNNs had grown deeper and costlier for accuracy, while robotics, driving and augmented reality
need timely recognition on limited hardware. Much small-network work optimised size, not speed
(Sec. 1, p. 1, Sec. 2, p. 1).

## Method

Notation: a square `D_F × D_F` feature map, `M` input channels, `N` output channels, a square
`D_K × D_K` kernel; stride 1 with padding, output the same size (Sec. 3.1, p. 2, footnote 1).
- A standard convolution filters and mixes channels in one step and costs
  `D_K·D_K·M·N·D_F·D_F` mult-adds (Eq. 2, p. 2).
- A depthwise separable convolution splits it in two. A depthwise convolution runs one spatial
  filter per input channel (cost `D_K·D_K·M·D_F·D_F`); a pointwise 1×1 convolution then mixes
  the channels into `N` outputs (cost `M·N·D_F·D_F`). Total is the sum, and the ratio to standard
  is `1/N + 1/D_K²` (Eq. 4-5, Sec. 3.1, p. 3).
- Parameters (the reader's derivation, matching Table 3, p. 5; biases and batchnorm not
  counted): standard `D_K²·M·N`, separable `D_K²·M + M·N`.
- Network: one full 3×3 stride-2 convolution (32 filters), then 13 depthwise-pointwise pairs up
  to 1024 channels, 7×7 average pooling and a fully connected softmax layer; 28 layers counting
  depthwise and pointwise separately. Batchnorm and ReLU follow every layer but the last;
  downsampling is by stride, not pooling (Table 1, Fig. 3, p. 4, Sec. 3.2, p. 3).
- Width multiplier `α ∈ (0, 1]` (typically 1, 0.75, 0.5, 0.25) thins every layer to `αM`, `αN`
  channels: cost `D_K·D_K·αM·D_F·D_F + αM·αN·D_F·D_F`, cost and parameters roughly `∝ α²`. The
  thinner net is trained from scratch (Eq. 6, Sec. 3.3, p. 4).
- Resolution multiplier `ρ ∈ (0, 1]`, set through the input size (224, 192, 160, 128), scales
  every feature map: cost `D_K·D_K·αM·ρD_F·ρD_F + αM·αN·ρD_F·ρD_F`, roughly `∝ ρ²`; parameters
  don't change (Eq. 7, Sec. 3.4, p. 5, Fig. 5, p. 6).
- Training: TensorFlow, asynchronous RMSprop; less regularisation and augmentation than large
  models (no side heads or label smoothing, limited small crops), little or no weight decay on
  depthwise filters; the same settings for every ImageNet model size (Sec. 3.2, p. 4).

## Assumptions

- A1: The networks are convolutional, with image-like input and square feature maps and kernels in
  the cost formulas (Sec. 3.1, p. 2, footnote 1)
- A2: Cost is counted in mult-adds and parameters, not measured run time (reader's inference,
  Sec. 4, p. 5)
- A3: Accuracy is that of models trained from scratch with supervision on ImageNet (reader's
  inference, Sec. 3.3, p. 4)
- A4: The kernels are 3×3 and the channel counts are in the tens or more (reader's inference,
  Sec. 3.1, p. 3)
- A5: The hardware's linear algebra runs dense 1×1 convolutions efficiently, as GEMM libraries do
  (Sec. 3.2, p. 4)
- A6: A larger trained teacher model is available for distillation (Sec. 4.5, p. 7, Sec. 4.7, p. 8)

## Claims

- C1: A depthwise separable convolution costs `1/N + 1/D_K²` of a standard one; with 3×3 kernels
  that is 8 to 9 times less computation [A1, A2, A4] (Sec. 3.1, p. 3)
- C2: On ImageNet, MobileNet (70.6%, 569M mult-adds, 4.2M parameters) loses about 1 point to the
  same architecture with full convolutions (71.7%, 4866M, 29.3M) [A2, A3, A4] (Table 4, p. 5)
- C3: 94.86% of MobileNet's mult-adds and 74.59% of its parameters are in 1×1 convolutions; depthwise
  3×3 takes 3.06% and 1.06%, the first full convolution 1.19% and 0.02%, the fully connected layer
  0.18% and 24.33% [A2] (Table 2, p. 4)
- C4: 1×1 convolutions need no memory reordering and map directly onto GEMM routines, so the
  architecture's dense computation is efficiently implementable [A5] (Sec. 3.2, p. 3, p. 4)
- C5: Thinner beats shallower at similar cost: 0.75 MobileNet (68.4%, 325M, 2.6M) is about 3 points
  better than MobileNet with the five 14×14×512 pairs removed (65.3%, 307M, 2.9M) [A2, A3]
  (Table 5, p. 5, Sec. 4.1, p. 5)
- C6: Width multiplier at 224 input, top-1 / mult-adds / parameters: α=1 70.6% / 569M / 4.2M;
  0.75 68.4% / 325M / 2.6M; 0.5 63.7% / 149M / 1.3M; 0.25 50.6% / 41M / 0.5M. Accuracy falls
  smoothly until 0.25, where the net is too small [A2, A3] (Table 6, p. 5, Sec. 4.2, p. 5)
- C7: Input resolution at α=1, top-1 / mult-adds: 224 70.6% / 569M; 192 69.1% / 418M; 160 67.2% /
  290M; 128 64.4% / 186M; parameters stay 4.2M [A2, A3] (Table 7, p. 5)
- C8: Over the 16 combinations of α in {1, 0.75, 0.5, 0.25} and resolution in {224, 192, 160, 128},
  accuracy is roughly linear in the log of mult-adds, with a jump at the very small α=0.25 models
  [A2, A3] (Fig. 4, p. 6, Sec. 4.2, p. 5)
- C9: MobileNet (70.6%, 569M, 4.2M) beats GoogleNet (69.8%, 1550M, 6.8M) with over 2.5 times less
  compute, and is 0.9 points below VGG-16 (71.5%, 15300M, 138M) while 32 times smaller and 27 times
  cheaper [A2, A3] (Table 8, p. 6, Sec. 4.2, p. 6)
- C10: 0.5 MobileNet-160 (60.2%, 76M, 1.32M) beats SqueezeNet (57.5%, 1700M, 1.25M) with 22 times
  less compute and AlexNet (57.2%, 720M, 60M) with 9.4 times less compute and 45 times fewer
  parameters [A2, A3] (Table 9, p. 6)
- C11: On Stanford Dogs, with web-data pretraining and fine-tuning, MobileNet-224 reaches 83.3%
  (569M, 3.3M) against Inception V3's 84% (5000M, 23.2M) [A2] (Table 10, p. 6, Sec. 4.3, p. 6)
- C12: PlaNet geolocation rebuilt on MobileNet (13M parameters against 52M) performs only slightly
  below PlaNet and far above Im2GPS on Im2GPS test images; PlaNet / MobileNet version: continent
  77.6 / 79.3%, country 64.0 / 60.3%, region 51.1 / 45.2%, city 31.7 / 31.7%, street 11.0 / 11.4%
  [A2] (Table 11, p. 6, Sec. 4.4, p. 7)
- C13: Distilled from an in-house face attribute classifier (86.9% mean AP, 1600M mult-adds), 1.0
  MobileNet-224 reaches 88.7% at 568M, and 0.25 MobileNet-128 86.4% at 15M, about 1% of the
  teacher's compute [A2, A6] (Table 12, p. 7, Sec. 4.5, p. 7)
- C14: As a COCO detector backbone, mAP / billion mult-adds under SSD 300: MobileNet 19.3% / 1.2,
  Inception V2 22.0% / 3.8, VGG 21.1% / 34.9. Faster-RCNN 300: 16.4% / 25.2, 15.4% / 118.2,
  22.9% / 64.3. Faster-RCNN 600: 19.8% / 30.5, 21.9% / 129.6, 25.7% / 149.6 [A2]
  (Table 13, p. 7)
- C15: FaceNet distilled into MobileNet (loss: squared difference of outputs) gets 79.4% at 1e-4
  with 286M mult-adds (1.0-160) and 78.3% at 185M (1.0-128), against FaceNet's 83% at 1600M
  [A2, A6] (Table 14, p. 8, Sec. 4.7, p. 7, p. 8)
- C16: In distillation, training on the teacher's outputs removes the need for ground-truth labels,
  so large unlabeled datasets can be used, and no regularisation (weight decay, early stopping) is
  needed [A6] (Sec. 4.5, p. 7)

## Implementation notes

- Width and resolution multipliers apply to the architecture of Table 1; each setting is trained
  from scratch (source: Sec. 3.3, p. 4)
- Learning rate, schedule, batch size, epochs and the weight decay value are not given (source:
  Sec. 3.2, p. 4)
- Table 1 prints the last depthwise layer as stride 2 with a 7×7 input and a 7×7×1024 output; read
  it as stride 1 (source: assumption, from the shapes in Table 1, p. 4)
- Channel rounding when `α` makes a non-integer count is not given (source: assumption: round to an
  integer, any consistent rule)
- Distillation emulation quality is measured as the per-attribute cross-entropy averaged over
  attributes (source: footnote 2, p. 7)

## Limitations / open questions

- No latency or throughput number appears anywhere, though the abstract and conclusion speak of
  trading latency for accuracy; every speed comparison is in mult-adds (reader's observation,
  Table 4-14). [[howard2017mobilenets#C1]] is an operation count, not a speed-up.
- Text says 0.5 MobileNet-160 is 4% better than AlexNet and SqueezeNet; Table 9 gives 3.0 and 2.7
  points (p. 6).
- The face attribute teacher has 75M parameters in the text and 7.5M in Table 12 (p. 7).
- The text gives PlaNet MobileNet "0.58 Million mult-adds"; given the 569M of the ImageNet model,
  0.58 billion is probably meant (reader's inference, Sec. 4.4, p. 7).
- Table 14 lists "0.75 MobileNet-128" twice with different numbers (75.2% / 166M and 72.5% / 108M),
  and its 1.0-128 row has more parameters than 1.0-160 (p. 8).
- Table 2 is a share of mult-adds, but the text calls it 95% of computation time (p. 4).
- The PlaNet numbers it is compared with come from an updated model and training set, not the
  same version as the published PlaNet model (Table 11, p. 6, Sec. 4.4, p. 7).
- Open question: on a phone GPU or NPU, do depthwise layers give the speed their mult-add count
  suggests?

## Related

- related [[simonyan2015very]]: VGG-16 is the large baseline of C9.
- related [[krizhevsky2012imagenet]]: AlexNet is a baseline of C10.
- uses [[hinton2014distilling]]: the knowledge distillation behind C13 (its reference 9), also used for
  C15.
- related [[jacob2018quantization]]: measures MobileNet latency on phone CPUs, float against integer
  arithmetic.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
