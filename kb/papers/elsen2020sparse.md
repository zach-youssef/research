---
id: elsen2020sparse
title: Fast Sparse ConvNets
authors: [Erich Elsen, Marat Dukhan, Trevor Gale, Karen Simonyan]
year: 2020
venue: CVPR 2020 (arXiv v1 read)
url: https://arxiv.org/abs/1911.09723
arxiv: 1911.09723
doi:
pdf_sha256: 7d4086ef72f86d1b34f4b91f3bbf5ac0ef99299b342fb2d24d65a49fd9bec35b
tags: [model-compression, pruning, unstructured-pruning, block-sparsity, sparsity, latency, on-device, mobilenet, webassembly]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Fast Sparse ConvNets

## TL;DR

New sparse 1x1-convolution kernels make 80-90% sparse MobileNets and EfficientNet run 1.3-2.4x faster
than dense ones at about equal ImageNet accuracy on one Snapdragon 835 big core. The measured gain is
well below the 2-4.4x FLOP reduction.

## Problem

Weight sparsity cuts FLOPs, but was widely thought not to speed up real inference; existing sparse
kernels targeted over 99% sparsity, not the 70-95% of pruned networks (Abstract, Sec. 1, p. 1).

## Method

- Replace dense 1x1 convolutions, which dominate MobileNet time, by sparse-times-dense matrix
  multiplies with activations in CHW layout; kernels process 16 spatial positions and 1, 2 or 4 output
  channels, in C with NEON, ordered to reuse the L1 cache (Sec. 3.2, pp. 3-4, Fig. 2-3). In XNNPACK.
- Sparsity from gradual magnitude pruning during training (Sec. 3.1, p. 2).
- Left dense: the first conv, EfficientNet's squeeze-excitation, and the final FC layer in MobileNets
  (sparse in EfficientNet, whose last conv is doubled to 2560 units) (Sec. 3.1, pp. 2-3).
- Output-channel blocks in later layers; a cache-aware MobileNetV2 variant changes expansion factors
  (Sec. 4.3-4.4, pp. 6-8, Table 3).
- Parameter counts of sparse models include a bitmask, 32 positions counting as one parameter (Fig. 1, p. 2).

## Assumptions

- A1: Networks are MobileNetV1, V2 and EfficientNet, whose time is dominated by 1x1 convolutions, at 224x224 input (Sec. 1, p. 1, Table 1, p. 5).
- A2: Sparsity is induced during training by gradual magnitude pruning, on ImageNet (Sec. 3.1, p. 2).
- A3: MobileNets: sparse models are trained 4x longer than usual. EfficientNet: 650 epochs instead of 350, with slower rate decay (the dense baseline did not improve with it) (Sec. 4.2, p. 6).
- A4: The runtime has these sparse kernels and CHW supporting kernels (XNNPACK) (Sec. 3.2-3.3, pp. 3-4).
- A5: ARM times are on a single big core of a Snapdragon 835 or 670; dense baselines run in TensorFlow Lite with Ruy (Sec. 4.5, p. 8).
- A6: WebAssembly times are on an Intel Xeon W-2135, not a phone; dense baselines use webml-polyfill (Table 1, p. 5).
- A7: Inference is single-image CPU inference in floating point (reader's inference, Sec. 4.5, p. 8).

## Claims

- C1: Snapdragon 835, ms and top-1, dense to sparse, MobileNetV1: 125 to 58 (70.9 to 72.0), 73 to 31 (68.4 to 68.4), 36 to 21 (63.3 to 64.4) [A1, A2, A3, A4, A5, A7] (Table 1, p. 5).
- C2: Snapdragon 835, MobileNetV2: 150 to 93 (75.0 to 74.5) or 102 (80% unstructured, 74.9), 83 to 54 (71.8 to 72.0), 64 to 40 (69.8 to 70.2) or 33 (cache-aware, 69.7), 33 to 26 (65.4 to 65.2) [A1, A2, A3, A4, A5, A7] (Table 1, p. 5).
- C3: EfficientNet on Snapdragon 835: dense b0 158 ms at 76.8, sparse b1 110 ms at 76.7 (85% unstructured) [A1, A2, A3, A4, A5, A7] (Table 1, p. 5).
- C4: The speed-up for about equal accuracy is 1.3-2.4x on Snapdragon 835 [A1, A2, A3, A4, A5, A7] (Sec. 5, p. 8).
- C5: Snapdragon 670 gains are smaller (recounted from Table 1): MobileNetV1 106 to 64, 64 to 34, 33 to 21 ms; MobileNetV2 1.4 129 to 91; EfficientNet 148 to 118 [A1, A2, A3, A4, A5, A7] (Table 1, p. 5).
- C6: In WebAssembly (no vector instructions) on a Xeon W-2135: MobileNetV1 271 to 97, 170 to 56, 96 to 36 ms; MobileNetV2 319 to 155, 197 to 95, 154 to 74, 92 to 41 [A1, A2, A3, A4, A6, A7] (Table 1, p. 5, Sec. 3.4, p. 4).
- C7: FLOPs fall much more than time: e.g. MobileNetV1 1120 to 268 MFLOPs for 125 to 58 ms, EfficientNet 730 to 220 for 158 to 110 ms [A1, A2, A4, A5] (Table 1, p. 5).
- C8: Sparse kernels reach 40-90% of the dense kernels' raw FLOP rate, so 2-7x more effective FLOPs once sparsity is counted (Snapdragon 835) [A1, A4, A5] (Sec. 4.1, p. 5, Fig. 4).
- C9: Sparse kernel throughput drops when the strip of activations exceeds the L1 cache, and a smaller drop comes beyond half of it [A4, A5] (Sec. 4.1, p. 5).
- C10: For the same FLOPs, sparser MobileNets are more accurate (70%, 80%, 90%), as are sparse than dense ones; in EfficientNet sparsity above 80% gives no further gain [A1, A2, A3] (Fig. 6, p. 7, App. C, p. 11).
- C11: In FLOP and parameter efficiency, sparse MobileNetV1 beats dense V2, sparse V2 matches dense EfficientNet and sparse EfficientNet beats all [A1, A2, A3] (Sec. 4.2, p. 6, Fig. 1).
- C12: Block sparsity costs accuracy according to the number of elements in a block, not its shape; the loss shrinks slightly in wider models [A1, A2] (Sec. 4.2, p. 6, Fig. 5).
- C13: Training 4x longer improves the sparse MobileNets but not the dense baselines; for EfficientNet, 650 epochs with slower decay does not improve the dense baseline [A1, A2] (Sec. 4.2, p. 6).
- C14: The cache-aware MobileNetV2 runs in 33 ms at 69.7 top-1 against 40 ms at 70.2 for the sparse width-1.15 model and 64 ms at 69.8 dense (Snapdragon 835) [A1, A2, A3, A4, A5] (Sec. 4.4, p. 8, Table 1, p. 5).
- C15: An AVX512 version of the kernels is 1.2x faster than Intel MKL (geometric mean over layers, MobileNetV1 and V2) [A1, A4] (App. A, p. 10, Fig. 9).
- C16: Variational dropout prefers sparsity that rises with depth, but hand-tuned non-uniform sparsity found no better models than uniform [A1, A2] (App. B, pp. 10-11).

## Implementation notes

- MobileNet hyperparameters: batch 4096, learning rate 5.6 (V1) or 3.84 (V2), momentum 0.9 or 0.92, L2 5e-5 or 4e-5, SGD with momentum (source: Table 2, p. 6)
- Pruning from iteration 28,000 to 112,000 every 2,000 for MobileNets; 23,000 to 105,000 for EfficientNet (source: Sec. 4.2, p. 6)
- Table 1's MobileNetV1 sparse models are 90% sparse, MobileNetV2 85% (source: Table 1, p. 5)
- A small game player with 3x3 full convolutions, large kernels or a low resolution would not get these kernels' speed-up as is; benchmark the actual layers (source: assumption)
- Whether current XNNPACK still supports these sparse operators and which layouts it needs must be checked before relying on it (source: assumption)

## Limitations / open questions

- Gains need sparse 1x1 convolutions; the paper does not accelerate other layer types by sparsity (reader's observation, Sec. 3.1, pp. 2-3).
- Several sparse models are slightly less accurate than the dense model they are compared with (e.g. 74.5 against 75.0) (Table 1, p. 5).
- Internal inconsistency: Table 1's caption blocks MobileNetV1 layer 12 with size 4 and MobileNetV2 layers 11 on with size 2; Sec. 4.3 says layers 6 on and 11 on, searched with size 4 (p. 5, p. 6, p. 8).
- Internal inconsistency: the conclusion says about 66% as many parameters; Table 1's sparse-to-dense ratios run from 53% to 97% (p. 5, p. 8).
- No energy, memory-bandwidth, thermal, multi-core, GPU or quantized measurement is reported (reader's observation).
- Open question: is the ratio the same at the much smaller sizes needed for several inferences per 16 ms frame budget (reader's question)?

## Related

- uses [[howard2017mobilenets]]: MobileNetV1 is sparsified and is a dense baseline
- uses [[sandler2018mobilenetv2]]: MobileNetV2 likewise, and the base of the cache-aware variant
- uses [[tan2019efficientnet]]: EfficientNet likewise

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
