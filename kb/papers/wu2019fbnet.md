---
id: wu2019fbnet
title: "FBNet: Hardware-Aware Efficient ConvNet Design via Differentiable Neural Architecture Search"
authors: [Bichen Wu, Xiaoliang Dai, Peizhao Zhang, Yanghan Wang, Fei Sun, Yiming Wu, Yuandong Tian, Peter Vajda, Yangqing Jia, Kurt Keutzer]
year: 2019
venue: CVPR 2019
url: https://arxiv.org/abs/1812.03443
arxiv: 1812.03443
doi:
pdf_sha256: 82d31dec56927a9a701413221623fae7a5f5f949ae699899df1bb4ab8238b6d1
tags: [neural-architecture-search, differentiable-search, latency-lookup-table, mobile-latency, efficient-architecture, image-classification, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# FBNet: Hardware-Aware Efficient ConvNet Design via Differentiable Neural Architecture Search

<!-- Copy read: arXiv v3 (10 pages, Appendix A on p. 10). Licence: arXiv's non-exclusive
distribution licence (abstract page); the note paraphrases and copies no figures. -->

## TL;DR

Gradient search over a per-layer block space, with latency from a per-operator lookup table measured
on the phone: FBNet-B gets 74.1% ImageNet top-1 at 295M FLOPs and 23.1 ms (Galaxy S8 CPU, int8),
with a 216 GPU-hour search. A net searched for one phone is slower on the other.

## Problem

The design space is combinatorial, the best architecture depends on input size and device, and
FLOPs don't always reflect latency; reinforcement-learning search trains thousands of candidates,
too costly to redo per case (Sec. 1, p. 1, p. 2).

## Method

- Fixed macro-architecture: a 3×3 stride-2 conv (16 filters), 22 searchable layers in stages of
  1, 4, 4, 4, 4, 4, 1 layers with 16, 24, 32, 64, 112, 184, 352 filters, then a 1×1 conv (1504
  for FBNet-A, 1984 for B and C), 7×7 average pool and a 1000-way layer (Table 1, p. 4).
- Block: 1×1 conv (ReLU), K×K depthwise (ReLU), linear 1×1 conv, shortcut when shapes match
  (Fig. 3, p. 4, Sec. 3.1, p. 3).
- Nine choices per layer: (kernel, expansion, groups) = (3,1,1), (3,1,2), (3,3,1), (3,6,1),
  (5,1,1), (5,1,2), (5,3,1), (5,6,1), and skip; grouped 1×1 convs add a channel shuffle. About
  9^22 ≈ 10^21 architectures (Table 2, Sec. 3.1, p. 4).
- Loss: `L = CE · α · log(LAT)^β`, LAT in microseconds (Eq. 2, Sec. 3.2, p. 4).
- Lookup table: `LAT(a) = Σ_l LAT(block at layer l)`, assuming each operator's runtime on the
  target is independent of the others; benchmarking "a few hundred operators" covers the space
  (Eq. 3, p. 4).
- Search: a stochastic super net holds all nine blocks per layer; layers sample independently with
  softmax(θ_l); Gumbel softmax makes the mask differentiable, so `LAT = Σ_l Σ_i m_{l,i} ·
  LAT(b_{l,i})` has a gradient in θ (Eq. 4-9, Sec. 3.3, p. 5).
- Per epoch, weights train on 80% of the training set (SGD) and θ on the other 20% (Adam), on 100
  random ImageNet classes, 90 epochs; architectures sampled from the final distribution are
  trained from scratch (Sec. 4.1, p. 6, App. A, p. 10).
- Latency setup: Samsung Galaxy S8 (Snapdragon 835), CPU, Caffe2 int8; baselines
  re-implemented by the authors and timed the same way (Sec. 4.1, p. 6, Table 3, p. 7).

## Assumptions

- A1: On the target processor each operator's runtime is independent of the others, as when
  operators run one by one; the paper says this holds for many mobile CPUs and DSPs (Sec. 3.2, p. 4)
- A2: Latencies are those of Caffe2 int8 on a Samsung Galaxy S8 (Snapdragon 835) CPU (Sec. 4.1,
  p. 6, Table 3, p. 7)
- A3: Accuracy is ImageNet top-1 of supervised models trained from scratch (App. A, p. 10)
- A4: The choice is made inside the fixed macro-architecture and nine-block space (Sec. 3.1, p. 3,
  p. 4)
- A5: An architecture distribution learned on a 100-class ImageNet subset ranks blocks well for the
  1000-class task (reader's inference, App. A, p. 10)
- A6: iPhone X (A11 Bionic) latencies are measured with an engine and compute unit the paper does
  not state (reader's inference, Sec. 4.3, p. 7)
- A7: The search trains the super net on a proxy of 100 random ImageNet classes for 90 epochs, on
  8 GPUs (Sec. 4.1, p. 6, App. A, p. 10)

## Claims

- C1: FLOP count does not always reflect latency; e.g. NASNet-A has FLOPs similar to MobileNetV1
  but is slower because of its fragmented cell structure (a result cited, not measured here) []
  (Sec. 1, p. 2)
- C2: A network's latency can be estimated by summing per-operator latencies from a table, which
  also makes latency differentiable in the block choices [A1] (Sec. 3.2, p. 4, Eq. 9, p. 5)
- C3: FBNet-A / B / C: 73.0 / 74.1 / 74.9% top-1, 4.3 / 4.5 / 5.5M parameters, 249 / 295 / 375M
  FLOPs, 19.8 / 23.1 / 28.1 ms on the S8 CPU [A2, A3, A4] (Table 3, p. 7)
- C4: Same phone and engine, ms / top-1 / FLOPs for the baselines: MobileNetV2 1.0, 1.3, 1.4:
  21.7 / 72.0 / 300M, 33.8 / 74.4 / 509M, 37.4 / 74.7 / 585M; ShuffleNetV2 1.5, 2.0: 22.0 / 72.6 /
  299M, 33.3 / 74.9 / 591M; MnasNet 23.7 / 74.0 / 317M; CondenseNet (G=C=8, 4), on a faster engine:
  28.4 / 71.0 / 274M, 28.7 / 73.8 / 529M [A2, A3] (Table 3, p. 7)
- C5: FBNet-B has about the accuracy of MobileNetV2-1.3 (74.1 vs 74.4%) at 1.46 times lower latency
  and 1.73 times fewer FLOPs, and beats MnasNet by 0.1 point, 0.6 ms and 22M FLOPs [A2, A3]
  (Sec. 4.1, p. 6, Table 3, p. 7)
- C6: The search takes 8 GPUs for 27 hours (216 GPU-hours), 421 times less than an estimated 91K
  for MnasNet, 222 times less than NASNet (48K), 27.8 times less than PNAS (6K), 1.33 times less
  than DARTS (288); the MnasNet and PNAS figures are estimates [A7] (Sec. 4.1, p. 6, Table 3, p. 7)
- C7: Searched per input size and width, FBNet vs MobileNetV2 (top-1, S8 CPU ms): 224/0.35: 65.3,
  10.7 vs 60.3, 9.3; 192/0.5: 65.9, 9.9 vs 63.9, 8.4; 128/1.0: 67.0, 9.0 vs 65.3, 8.4; 128/0.5:
  60.0, 5.1 vs 57.7, 4.8; 96/0.35: FBNet-1 50.2, 2.9 and FBNet-2 51.9, 3.6 vs 45.5, 3.8
  [A2, A3, A4] (Table 4, p. 8)
- C8: FLOPs of the same six comparisons, FBNet vs MobileNetV2: 72 vs 59M, 73 vs 71M, 92 vs 99M, 32
  vs 32M, 12.9 vs 11M and 13.7 vs 11M [A4] (Table 4, p. 8)
- C9: The smallest FBNet (96 input, 0.35 width) runs in 2.9 ms (345 frames/s) at batch size 1 on
  the S8, with 50.2% top-1 [A2, A3] (Sec. 4.2, p. 7, Sec. 5, p. 8)
- C10: At 96 input the searched net skips many layers and is much shallower than the 224 ones;
  the authors conjecture that a smaller input needs a smaller receptive field [A4] (Sec. 4.2, p. 7,
  Fig. 4, p. 7)
- C11: Searched for each phone, accuracy is similar (FBNet-iPhoneX 73.20%, FBNet-S8 73.27%) but
  latency isn't portable: iPhoneX net 19.84 ms on iPhone X, 23.33 ms on S8; S8 net 22.12 ms on S8,
  27.53 ms on iPhone X, 39% above the iPhone net [A2, A3, A4, A6] (Table 5, p. 8, Sec. 4.3, p. 7)
- C12: FBNet-iPhoneX has more FLOPs than FBNet-S8 (322 vs 293M) and about the same parameters
  (4.47 vs 4.43M), yet is the faster of the two on iPhone X [A2, A6] (Table 5, p. 8)
- C13: Depthwise operator times differ sharply between the phones: three 3×3 ops are faster on
  iPhone X and three 5×5 ops are faster on the S8, and each search adopted the ones fast on its
  target; read off the chart, the largest 5×5 op takes about 1050 µs on iPhone X and 300 µs on S8,
  and the 3×3 ops about a third as long on iPhone X as on S8 [A2, A6] (Fig. 5, Sec. 4.3, p. 8)

## Implementation notes

- Super net: batch 192; weights SGD, lr 0.1 cosine, momentum 0.9, weight decay 1e-4; θ Adam, lr
  1e-2, weight decay 5e-4; θ frozen for the first 10 epochs, else cheap blocks win before their
  weights are trained (source: App. A, p. 10)
- Temperature starts at 5.0 and is multiplied by exp(−0.045) each epoch; α = 0.2, β = 0.6; six
  architectures are sampled at the end (source: App. A, p. 10)
- Final training of FBNet-A, B, C: batch 256 on 8 GPUs, 360 epochs, lr 0.1 divided by 10 at 90,
  180, 270, momentum 0.9, weight decay 4e-5, dropout 0.2 at the last convolution, GoogleNet
  augmentation; protocols for other sizes are not given (source: App. A, p. 10)
- Search in PyTorch, final models trained in Caffe2; code and models at
  https://github.com/facebookresearch/mobile-vision, not read (source: Sec. 4.1, p. 6, Abstract)
- Thread count, core pinning, number of timed runs and the statistic reported are not given for
  either the table or the networks (source: Sec. 4.1, p. 6)
- Batch size 1 is stated only for the smallest model; assume it for the other phone timings
  (source: assumption, Sec. 5, p. 8)
- How the table treats the fixed first and last layers, and operator hand-off overhead, is not
  said; measure them once and add a constant (source: assumption)

## Limitations / open questions

- The additivity assumption is argued only for sequential mobile CPUs and DSPs; nothing is tested
  on a phone GPU or NPU, and no table-vs-measured error is reported (Sec. 3.2, p. 4)
- The abstract and conclusion call FBNet-B "2.4x smaller" than MobileNetV2-1.3; Table 3 gives 1.73
  times fewer FLOPs and 1.18 times fewer parameters, as the text of Sec. 4.1 says for FLOPs
  (Abstract, Table 3, p. 7)
- "1.5% to 6.4%" gains over MobileNetV2: Table 4's smallest gain is 1.7 points; and "similar
  latency" covers up to 18% slower (9.9 vs 8.4 ms) (Sec. 4.2, p. 7, Table 4, p. 8)
- 216 GPU-hours is the super-net search; the from-scratch training of the sampled architectures is
  not counted in it (reader's reading, Sec. 4.1, p. 6, App. A, p. 10)
- Open question: the 100-class proxy's effect on the chosen architecture is not ablated, and there
  is no random-search control.
- Open question: does a summed table stay accurate on a GPU delegate or NPU, where fusion, layout
  and synchronisation couple neighbouring operators?

## Related

- related [[tan2019mnasnet]]: measures whole-model latency on a phone inside an RL search; main
  searched baseline and the search-cost comparison.
- uses [[sandler2018mobilenetv2]]: its inverted-bottleneck block shapes the search space; main
  manual baseline.
- related [[ma2018shufflenet]]: ShuffleNet V2 is a baseline; also argues FLOPs mispredict speed.
- related [[howard2017mobilenets]]: depthwise separable convolution.
- related [[yang2018netadapt]]: cited as adapting existing nets; also sums latency from per-layer
  lookup tables.
- uses [[zhang2018shufflenet]]: its channel shuffle goes with the grouped 1×1 convolutions.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
