---
id: yang2018netadapt
title: "NetAdapt: Platform-Aware Neural Network Adaptation for Mobile Applications"
authors: [Tien-Ju Yang, Andrew Howard, Bo Chen, Xiao Zhang, Alec Go, Mark Sandler, Vivienne Sze, Hartwig Adam]
year: 2018
venue: ECCV 2018
url: https://arxiv.org/abs/1804.03230
arxiv: 1804.03230
doi:
pdf_sha256: 16fccb1f706f48f180b09a83ad3d0c9e3107ef0c0d2a9387fb6b3167a81a9521
tags: [pruning, filter-pruning, latency-lookup-table, on-device, mobilenet, efficient-architecture, image-classification]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# NetAdapt: Platform-Aware Neural Network Adaptation for Mobile Applications

<!-- Copy read: arXiv v2 (16 pages, no appendix; pp. 15-16 are references). Licence: arXiv's
non-exclusive distribution licence 1.0 (abstract page); the note paraphrases and copies no figures. -->

## TL;DR

Shrinks a pretrained CNN one layer at a time, choosing filter counts from latency measured on the
target phone (summed from per-layer lookup tables), until a budget is met. On MobileNets it is up
to 1.7× faster than width multipliers at equal or higher ImageNet accuracy (Pixel 1 CPU).

## Problem

Network simplification usually targets multiply-accumulates (MACs) or weight counts, which can be
far from latency or energy, with a relationship that is non-linear and platform-dependent.
Hand-designing for each platform needs hardware and toolchain knowledge that is often unavailable
(Sec. 1, pp. 1-2).

## Method

- Goal: maximise accuracy subject to `Res_j(Net) ≤ Bud_j` for each resource, solved as a sequence
  of problems, each tightening the previous network's consumption by `ΔR_{i,j}` (the "resource
  reduction schedule") (Eq. 1-2, Sec. 3.1, pp. 4-5).
- One iteration (Alg. 1, Fig. 2, pp. 5-6): for each of the K CONV/FC layers separately, (1) pick
  the largest filter count that meets the current constraint, accounting for the input channels
  removed from following layers; (2) keep the filters of largest L2 norm; (3) short-term
  fine-tune the whole network. Keep the most accurate of the K proposals. When the budget is met,
  long-term fine-tune once to convergence (Sec. 3.2-3.3, pp. 5-7).
- Whole filters are removed, not single weights (Sec. 3.2, pp. 5-6).
- Latency model (Sec. 3.4, pp. 7-8; Fig. 3): per-layer lookup tables measured in advance on the
  device, indexed by input channel count and filter count; network latency is the sum of the
  layers' entries. Layers with the same shape and feature-map size are measured once. A
  network-wide table would grow exponentially with depth.
- Algorithm settings, MobileNetV1 (Sec. 4.1, p. 9): each depthwise layer is adapted with its
  pointwise layer, and filters are chosen from the pointwise layer. For the small network (50%
  width, 128 input) the latency reduction starts at 0.5 and decays by 0.96 per iteration (Table 2
  gives the initial value in ms); other networks scale the initial value with their latency.
- Training (Sec. 4.1, p. 9): 10,000 training images (10 per class) are held out to pick proposals;
  short-term fine-tuning uses the rest, long-term the whole training set. MorphNet's training
  configuration with batch 128 instead of 96; learning rate 0.045 long-term, 0.0045 short-term.
  Accuracies are reported on the validation set.
- Measurement (Sec. 4.1, pp. 9-10): mobile CPU is one large core of a Google Pixel 1 with
  TensorFlow Lite; mobile GPU is a Samsung Galaxy S8 with Qualcomm's SNPE benchmarking tool; each
  latency is the median of 11 measurements.
- MobileNetV2 (Sec. 4.5, p. 14): only inner (expansion) layers are adapted individually, or all
  bottleneck layers of one resolution in lockstep; 10k short-term iterations, initial latency
  reduction 1 ms, decay 0.995, batch 96, dropout and label smoothing.

Table 2 (p. 13), small MobileNetV1 (initial reduction ms, decay, iterations, top-1, latency):
0.5, 0.96, 28, 47.7%, 4.63 ms; 0.5, 1.0, 20, 47.4%, 4.71 ms; 0.8, 0.95, 20, 46.7%, 4.65 ms.

Table 1 (p. 12), the rows C8 and C9 leave out: MorphNet 46.0%, 15.0M MACs, 6.52 ms; ADC 69.1%,
304.2M, 79.2 ms; the 75% MobileNetV1 (224) baseline is 68.8%.

## Assumptions

- A1: the task is ImageNet image classification, supervised (Sec. 4, p. 8)
- A2: the starting network is a pretrained MobileNet (V1 or V2), already compact; larger networks
  such as ResNet and VGG are not tried (Sec. 4, p. 8)
- A3: latency is that of the stated device and engine: one large Pixel 1 CPU core with TensorFlow
  Lite, or the Galaxy S8 GPU with SNPE (Sec. 4.1, pp. 9-10)
- A4: the network's latency is close enough to the sum of separately measured layer latencies
  (Sec. 3.4, pp. 7-8)
- A5: training data and time are available to fine-tune many proposals per iteration and then the
  final network (reader's inference, Sec. 3.3, p. 7)

## Claims

- C1: NetAdapt is up to 1.7× faster (measured latency) than width/resolution multipliers (small
  MobileNetV1, Pixel 1 CPU) at equal or higher accuracy; against the automatic methods it is up to
  1.6× (MorphNet) and 1.2× (ADC) faster, and on MobileNetV2 about 1.2× faster than multipliers
  [A1, A2, A3] (Sec. 4.2, Sec. 4.5, Fig. 5, Fig. 6, Table 3, p. 10, p. 11, p. 14)
- C2: summed per-layer lookup-table latency is highly correlated with the real latency on one
  Pixel 1 CPU core while adapting 100% MobileNetV1 at 224, closely enough for NetAdapt to use
  [A3] (Sec. 3.4, Fig. 4, p. 8)
- C3: adapting 50% MobileNetV1 (128) on the Pixel 1 CPU, NetAdapt is up to 1.7× faster than the
  width/resolution multipliers at the same or higher top-1, and 1.6× faster than MorphNet with
  0.3% higher top-1 [A1, A2, A3] (Sec. 4.2, Fig. 5, p. 10)
- C4: adapting 100% MobileNetV1 (224) on the Pixel 1 CPU, NetAdapt is 1.4× faster than the
  multipliers and 1.2× faster than ADC with higher accuracy (+0.2% and +0.4% top-1 at the marked
  points) [A1, A2, A3] (Sec. 4.2, Fig. 6, pp. 10-11)
- C5: adding dropout and label smoothing raises the adapted MobileNetV1 networks' accuracy by up
  to 1.3% [A1, A2] (Sec. 4.2, Fig. 6, pp. 10-11)
- C6: adapting 100% MobileNetV1 (224) on the Galaxy S8 GPU, NetAdapt beats the multipliers and ADC
  by up to 1.2× in speed with higher accuracy (marked points: 1.2× and +0.2% against multipliers,
  1.1× and +0.1% against ADC) [A1, A2, A3] (Sec. 4.2, Fig. 7, p. 11)
- C7: on the S8 GPU about 6.2 ms, 38% of the unadapted 100% MobileNetV1's latency, cannot be
  reduced, and SNPE's per-layer breakdown omits costs such as feature-map movement, which hurts
  the lookup tables' precision; both are given as why the GPU gain is smaller than the CPU gain
  [A2, A3] (Sec. 4.2, p. 11)
- C8: a network with fewer MACs can be slower: on the Pixel 1 CPU, NetAdapt run on a MAC budget
  from the small network gives 11.0M MACs (81% of 25% MobileNetV1 (128)'s 13.6M) but 6.01 ms
  against 4.65 ms (129%), with top-1 46.3% against 45.1% [A1, A2, A3]
  (Sec. 4.3, Table 1, p. 12)
- C9: with MACs as the metric on the large network, NetAdapt gets 69.1% top-1 at 284.3M MACs (87%
  of 75% MobileNetV1 (224)'s 325.4M) yet 74.9 ms against 69.3 ms [A1, A2, A3]
  (Table 1, p. 12)
- C10: without short-term fine-tuning, proposal accuracy falls to nearly zero and the choice
  between proposals follows noise; 10k iterations keep accuracy above 20%, and 40k gives a good
  accuracy/speed trade-off for the small MobileNetV1 [A1, A2]
  (Sec. 4.3, Fig. 8, pp. 12-13)
- C11: long-term fine-tuning adds 3.4% top-1 on average (1.8% to 4.5%) over short-term-only
  networks, adapting the small MobileNetV1 [A1, A2] (Sec. 4.3, Fig. 9, pp. 12-13)
- C12: a larger resource reduction per iteration shortens adaptation at an accuracy cost; at equal
  iteration counts a smaller initial reduction with slower decay is preferable [A1, A2, A3]
  (Sec. 4.3, Table 2, p. 13)
- C13: matched in latency to 25% MobileNetV1 (128), NetAdapt removes more filters than the
  multipliers in layers 7 to 10, keeps more in layer 6 (where resolution drops) and keeps more in
  the last CONV layer, 13 [A1, A2, A3] (Sec. 4.4, Fig. 10, pp. 13-14)
- C14: adapting 100% MobileNetV2 (224) on the Pixel 1 CPU gives 70.9% top-1 at 63.6 ms against 75%
  MobileNetV2's 69.8% at 64.5 ms, or 70.2% at 55.5 ms; the authors call these early results
  [A1, A2, A3] (Sec. 4.5, Table 3, p. 14)

## Implementation notes

- A lookup table must be built per device and engine; the paper gives the indexing (input channels
  × filters, per layer shape and feature-map size) but not the measurement harness, the grid
  spacing of channel counts, warm-up or repetitions per table entry (source: Sec. 3.4, Fig. 3).
- Whether table entries use the 11-run median of the whole-network numbers is not stated
  (source: Sec. 4.1, pp. 9-10).
- Measure whole networks too: the table is only an estimate, and Fig. 4's points sit somewhat
  below the diagonal at the high end, about 134 ms estimated for about 122 ms real
  (source: assumption: read from Fig. 4 by eye).
- Large MobileNetV1's initial latency reduction is 8× the small one's, as its latency is about 8×
  (source: Sec. 4.2, p. 10).
- Whether the TensorFlow Lite models are float or quantised, and clock or thermal control, are not
  stated (source: Sec. 4.1, pp. 9-10).
- Graph-read phone timings: on the Pixel 1 CPU, 100% MobileNetV1 (224) is about 122 ms and 70.8%
  top-1, and 50% MobileNetV1 (128) about 13 ms; on the S8 GPU the unadapted large network is about
  16 ms (source: assumption: read from Fig. 5, Fig. 6 and Fig. 7; 6.2 ms / 38% agrees).

## Limitations / open questions

- The S8 GPU tables miss non-compute time, and a large part of that latency does not shrink with
  filter counts (Sec. 4.2, p. 11).
- Only latency (and MACs as a stand-in) is optimised; energy and several budgets at once are
  described as supported but not run (reader's observation; Sec. 3.1, p. 4).
- Only filter counts change: depth, kernel size and input resolution stay fixed during adaptation
  (reader's inference, Sec. 3.2, pp. 5-6).
- No GPU latency table, per-layer timings or NPU/DSP results are given (reader's observation).
- Open question: how much of the gain over multipliers survives on later engines and delegates,
  and for small-input game policies where fixed overheads may dominate, as on the S8 GPU?

## Related

- uses [[howard2017mobilenets]]: the networks adapted and the multiplier baseline.
- uses [[sandler2018mobilenetv2]]: the second network adapted (Sec. 4.5).
- related [[howard2019mobilenetv3]]: later work that uses NetAdapt for its layer-wise search.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
