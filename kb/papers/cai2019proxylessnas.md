---
id: cai2019proxylessnas
title: "ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware"
authors: [Han Cai, Ligeng Zhu, Song Han]
year: 2019
venue: ICLR 2019
url: https://arxiv.org/abs/1812.00332
arxiv: 1812.00332
doi:
pdf_sha256: 144563c6ffd5c845d3aeef818c4475ff9bbc0a2c367869dc4669ce6433238a10
tags: [neural-architecture-search, latency-prediction, on-device, mobilenet, efficient-architecture, image-classification]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware

<!-- Copy read: arXiv v2 (13 pages: body pp. 1-10, references pp. 10-12, appendices p. 13). Licence:
CC BY 4.0 (abstract page); the note paraphrases and copies no figures. -->

## TL;DR

Searches architectures directly on ImageNet by training one over-parameterised network with a single
active path, adding a predicted-latency term to the loss. Its phone model: 74.6% top-1 at 78 ms on a
Pixel 1 (200 GPU hours); models specialised for GPU, CPU and phone are slow on the other two.

## Problem

Earlier NAS cost too much to run on large tasks (e.g. 10^4 GPU hours), so it searched on proxies
(smaller data, fewer blocks, fewer epochs) and repeated the found block. Differentiable NAS keeps
every candidate path in memory, so memory grows linearly with the candidate set (Sec. 1, pp. 1-2).

## Method

- Over-parameterised network: every edge is a mixed operation of N candidate paths, with real
  architecture parameters giving path probabilities by softmax (Sec. 3.1, Eq. 1, pp. 3-4).
- Path binarisation: sample binary gates so one path is active; weights and architecture
  parameters are updated alternately, on training and validation data; at the end keep each
  edge's highest-weight path (Sec. 3.2, Eq. 2-3, p. 4).
- Gradient version (Proxyless-G): a BinaryConnect-style estimate, `∂L/∂g` in place of `∂L/∂p`; to
  save memory each step samples two paths, updates those, and rescales so unsampled weights are
  unchanged (Eq. 4, p. 5). App. D (p. 13) gives a way to compute the full gradient without storing
  every output, removing the need for the approximation.
- Latency: a block's expected latency is `Σ_j p_j · F(o_j)`, F a latency prediction model; the
  network's is the sum over blocks, as they run in sequence; the loss is
  `CE + λ1·||w||² + λ2·E[latency]` (Eq. 5-7, pp. 5-6).
- REINFORCE version (Proxyless-R): sampled gates, reward `ACC(m) × [LAT(m)/T]^w` with target
  latency T (Eq. 8, p. 6; p. 8).
- Phone latency model (App. B, p. 13): 5,000 architectures sampled from the search space and
  measured on a Google Pixel 1 with TensorFlow Lite, 4,000 to build the model and the rest to
  test it. Features: operator type; input and output feature-map sizes; other attributes such as
  kernel size, stride and expansion ratio. The model predicts F during search; reported final
  latencies are measured. The paper does not say it is a lookup table, or give its functional
  form. Reasons for it: a precise on-device measurement averages hundreds of runs (about 20 s),
  and a phone farm is costly.
- ImageNet space (Sec. 4.2, p. 8): MobileNetV2 backbone; MBConv with kernel {3, 5, 7} and
  expansion {3, 6}, plus a zero op so residual blocks can be skipped; each block chosen on its own.
- ImageNet search: 50,000 training images held out for architecture updates; Adam with initial
  learning rate 0.001; weights trained on the rest at batch 256 (p. 8).
- CIFAR-10 (Sec. 4.1, pp. 6-7; App. A, p. 13): tree-structured cells on a PyramidNet backbone,
  7 candidate ops, B=18, F=400, 648 decisions; 5,000 validation images; Adam 0.006 (G) or 0.01
  (R); the derived network is retrained for 300 epochs, 600 with DropPath.
- Latency measurement (Sec. 4.2, pp. 7-8): GPU is a V100 at batch 8; CPU a server with two
  2.40 GHz Intel Xeon E5-2640 v4 at batch 1; phone a Google Pixel 1 at batch 1.

Table 2 (p. 8), ImageNet under an 80 ms phone constraint (top-1, top-5, Pixel 1 latency, search GPU
hours): MobileNetV1 70.6, 89.5, 113 ms, manual; MobileNetV2 72.0, 91.0, 75 ms, manual; NASNet-A
74.0, 91.3, 183 ms, 48,000; AmoebaNet-A 74.5, 92.0, 190 ms, 75,600; MnasNet 74.0, 91.8, 76 ms,
40,000; MnasNet (their impl.) 74.0, 91.8, 79 ms, 40,000; Proxyless-G 71.8, 90.3, 83 ms, 200;
Proxyless-G + latency loss 74.2, 91.7, 79 ms, 200; Proxyless-R 74.6, 92.2, 78 ms, 200.

Table 3 (p. 9), top-1 and V100 latency: MobileNetV2 72.0, 6.1 ms; ShuffleNetV2 1.5× 72.6, 7.3 ms;
ResNet-34 73.3, 8.0 ms; NASNet-A 74.0, 38.3 ms; DARTS 73.1, none; MnasNet 74.0, 6.1 ms; Proxyless
(GPU) 75.1, 5.1 ms.

Table 4 (p. 10), top-1, then GPU / CPU / phone latency: Proxyless (GPU) 75.1, 5.1 / 204.9 / 124 ms;
Proxyless (CPU) 75.3, 7.4 / 138.7 / 116 ms; Proxyless (mobile) 74.6, 7.2 / 164.1 / 78 ms.

## Assumptions

- A1: the task is supervised image classification, with enough data to train an over-parameterised
  network and the final model (reader's inference, Sec. 4, p. 6)
- A2: the search space is a fixed backbone with a hand-chosen candidate set per edge: MBConv on a
  MobileNetV2 backbone (ImageNet), tree cells on PyramidNet (CIFAR-10)
  (Sec. 4.1, Sec. 4.2, pp. 6-8)
- A3: phone latency is that of a Google Pixel 1 at batch 1, under TensorFlow Lite; the engine is
  stated for the latency model's measurements, and taken here to hold for the reported latencies
  too (reader's inference, Sec. 4.2, App. B, p. 8, p. 13)
- A4: server latencies are on a V100 at batch 8 or a dual Xeon E5-2640 v4 at batch 1
  (Sec. 4.2, pp. 7-8)
- A5: operations run one after another, so latencies add (Sec. 3.3.1, p. 5)

## Claims

- C1: binarising paths keeps one path's activations in memory, bringing search memory to the level
  of training a compact model, over an order of magnitude less than keeping all paths
  [] (Sec. 3.2, p. 4)
- C2: on CIFAR-10 with Cutout, Proxyless-G reaches 2.08% test error with 5.7M parameters against
  AmoebaNet-B's 2.13% with 34.9M (about 6× more); Proxyless-R reaches 2.30% with 5.8M
  [A1, A2] (Sec. 4.1, Table 1, p. 7)
- C3: the phone latency model predicts measured Pixel 1 latency with 0.75 ms RMSE on held-out
  architectures [A2, A3] (Fig. 5, App. B, p. 8, p. 13)
- C4: at 78 ms on the Pixel 1, Proxyless-R (mobile) reaches 74.6% top-1, 2.6 points above
  MobileNetV2 (72.0% at 75 ms) [A1, A2, A3] (Sec. 4.2, Table 2, pp. 8-9)
- C5: at about 74.6% top-1, MobileNetV2 (width-scaled) takes 143 ms on the Pixel 1 against 78 ms,
  1.83× slower, and the searched model outperforms width-scaled MobileNetV2 at every latency
  setting shown [A1, A2, A3] (Sec. 4.2, Fig. 4, pp. 8-9)
- C6: it has 0.6 points higher top-1 than MnasNet at, the text says, slightly lower phone latency,
  with 200× fewer search GPU hours (200 against an estimated 40,000)
  [A1, A2, A3] (Sec. 4.2, Table 2, App. C, p. 8, p. 9, p. 13)
- C7: without the latency loss, Proxyless-G finds a 158 ms network that, width-scaled to 83 ms,
  gets 71.8% top-1, 2.4 points below Proxyless-G with the latency loss (74.2% at 79 ms), so latency
  should be a direct objective [A1, A2, A3] (Sec. 4.2, Table 2, p. 8, p. 9)
- C8: searched for the V100, the model reaches 75.1% top-1 at 5.1 ms, 3.1 and 1.1 points above
  MobileNetV2 and MnasNet and 1.2× faster than both (6.1 ms)
  [A1, A2, A4] (Sec. 4.2, Table 3, p. 9)
- C9: models optimised for one platform are not fast on the others: the GPU model takes 124 ms on
  the phone and the CPU model 116 ms against the phone model's 78 ms; the phone model takes 7.2 ms
  on the GPU against 5.1 ms and 164.1 ms on the CPU against 138.7 ms
  [A2, A3, A4] (Sec. 4.2, Table 4, pp. 9-10)
- C10: the GPU model is shallower and wider, especially in early high-resolution stages, and prefers
  large MBConv ops such as 7×7 MBConv6; the CPU model is deeper and narrower with smaller ops
  [A2, A4] (Sec. 4.2, Fig. 6, pp. 9-10)
- C11: on all three platforms the searched models prefer larger MBConv ops in the first block of
  each downsampling stage; the authors suppose this preserves information
  [A2, A3, A4] (Sec. 4.2, Fig. 6, pp. 9-10)

## Implementation notes

- The latency model's form is not stated and the paper does not call it a lookup table; its
  per-op features and Eq. 5's per-op F are consistent with a per-op table or a regressor, built
  from 4,000 sampled architectures. Check the authors' code before choosing; repetitions per
  measurement beyond "hundreds" must also be chosen (source: Eq. 5, App. B, p. 13).
- Because Eq. 5 uses one F per candidate op per block, F must give a per-op latency; how the
  whole-architecture measurements are decomposed into these is not stated
  (source: assumption: reader's reading of Eq. 5 and App. B).
- Not stated: λ1, λ2, the reward's T and w, the number of searchable blocks, search epochs, phone
  thread count or core, float or quantised inference, and the final models' ImageNet training
  recipe (source: assumption: absent from the whole paper; check the authors' code).
- Authors' pretrained models and evaluation code: github.com/MIT-HAN-LAB/ProxylessNAS
  (source: footnote 1, p. 1); not read for this note.

## Limitations / open questions

- Internal inconsistency: the text says phone latency is "slightly lower" than MnasNet's, but
  Table 2 has 78 ms against MnasNet's 76 ms; it is lower only than the authors' MnasNet
  re-implementation (79 ms) (Sec. 4.2, p. 9, Table 2, p. 8).
- Fig. 5 shows test points from about 80 to 130 ms, so the 0.75 ms error says little about much
  faster networks, e.g. under 16.7 ms (reader's observation; Fig. 5, p. 8).
- Phone results are for one 2016-class phone and engine; no phone GPU or NPU is measured
  (reader's observation; Sec. 4.2, p. 8).
- The 40,000-hour MnasNet cost is the authors' estimate, for 8,000 models of 5 epochs on V100s
  (App. C, p. 13).
- Open question: does an additive latency model hold on a phone GPU or NPU, where operators can be
  fused and data transfer costs are shared?

## Related

- uses [[sandler2018mobilenetv2]]: backbone, MBConv candidates and phone baseline.
- related [[howard2017mobilenets]]: MobileNetV1 baseline in Table 2.
- related [[he2016deep]]: ResNet-34 baseline in Table 3.
- related [[han2016compression]]: cited for the pruning view of search.
- related [[tan2019mnasnet]]: main NAS baseline.
- related [[ma2018shufflenet]]: ShuffleNet V2, a GPU baseline in Table 3.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
