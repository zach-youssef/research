---
id: hu2018squeeze
title: "Squeeze-and-Excitation Networks"
authors: [Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu]
year: 2018
venue: CVPR 2018 (journal version read, accepted by TPAMI)
url: https://arxiv.org/abs/1709.01507
arxiv: 1709.01507
doi:
pdf_sha256: d6e451c492c7c492fdcf1e40265bae9bf51fd9ecb45e624aaaeeebcdb38b2828
tags: [convolutional-network, squeeze-and-excitation, channel-attention, efficient-architecture, image-classification, object-detection]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Squeeze-and-Excitation Networks

<!-- Copy read: arXiv v4 (13 pages: body pp. 1-11, appendix pp. 11-12, references pp. 12-13), the
journal version of the CVPR 2018 paper ("accepted by TPAMI" is from the arXiv abstract page's
comment, not the PDF). Licence: arXiv's non-exclusive distribution licence 1.0
(abstract page); the note paraphrases and copies no figures. -->

## TL;DR

The SE block rescales a CNN's channels by gates computed from their global averages. It cuts
ImageNet error across many architectures for under 1.5% more FLOPs (ResNet-50: 0.26%,
top-5 7.48 to 6.62%); parameters rise about 10% there, 33% on ShuffleNet 1×. No phone timing.

## Problem

Convolution mixes channel and spatial information only locally and models channel dependencies
implicitly; each unit cannot use context outside its receptive field (Sec. 3, Sec. 3.1, p. 3).

## Method

- Squeeze: global average pool each of the C feature maps to a C-vector z (Eq. 2, p. 3).
- Excitation: `s = σ(W2 δ(W1 z))`, two FC layers with reduction ratio r (C to C/r to C), ReLU δ,
  sigmoid σ (Eq. 3, p. 3).
- Scale: multiply each feature map by its s_c (Eq. 4, p. 3).
- Placement: after each Inception module, or on the residual branch before the addition; after the
  nonlinearity in plain nets (Sec. 3.3, Fig. 2, Fig. 3, p. 4).
- Added weights: `(2/r) Σ_s N_s C_s²` over stages s with N_s blocks of C_s channels (Eq. 5, p. 4).
- ImageNet training for the large models: random scale and aspect crops to 224 (299 for
  Inception-ResNet-v2), flips, mean RGB subtraction; synchronous SGD, momentum 0.9, batch 1024,
  learning rate 0.6 divided by 10 every 30 epochs, 100 epochs; r=16 (Sec. 5.1, p. 5).
- Mobile networks (MobileNet, ShuffleNet): batch 256, 8 GPUs, less aggressive augmentation and
  regularisation as in ShuffleNet, SGD momentum 0.9, learning rate 0.1 divided by 10 on
  validation-loss plateaus, about 400 epochs (Sec. 5.1, p. 6).
- Ablations (ResNet-50): no biases in the excitation FC layers; learning rate 0.1 until plateau
  (about 300 epochs), divided by 10 three times; label smoothing (Sec. 6, p. 8).

Table 3 (p. 6), mobile nets: top-1 / top-5 error, MFLOPs, parameters, baseline (re-implemented)
to SE: 1.0 MobileNet-224 28.4/9.4, 569, 4.2M to 25.3/7.7, 572, 4.7M; ShuffleNet 1× (g=3)
32.6/12.5, 140, 1.8M to 31.0/11.1, 142, 2.4M.

Table 2 (p. 5), top-1 / top-5 error, baseline re-implementation to SE:

| Network | baseline | SE | GFLOPs |
|---|---|---|---|
| ResNet-50 | 24.80 / 7.48 | 23.29 / 6.62 | 3.86 to 3.87 |
| ResNet-101 | 23.17 / 6.52 | 22.38 / 6.07 | 7.58 to 7.60 |
| ResNet-152 | 22.42 / 6.34 | 21.57 / 5.73 | 11.30 to 11.32 |
| ResNeXt-50 | 22.11 / 5.90 | 21.10 / 5.49 | 4.24 to 4.25 |
| ResNeXt-101 | 21.18 / 5.57 | 20.70 / 5.01 | 7.99 to 8.00 |
| VGG-16 (with BN) | 27.02 / 8.81 | 25.22 / 7.70 | 15.47 to 15.48 |
| BN-Inception | 25.38 / 7.89 | 24.23 / 7.14 | 2.03 to 2.04 |
| Inception-ResNet-v2 | 20.37 / 5.21 | 19.80 / 4.79 | 11.75 to 11.76 |

## Assumptions

- A1: supervised image recognition with convolutional networks (reader's inference, Sec. 5, p. 5)
- A2: each SE network and its baseline are trained from scratch with identical settings (for
  ImageNet and Places365) (Sec. 5.1, Sec. 5.2, pp. 5-7)
- A3: ablation results are for ResNet-50 with the Sec. 6 long schedule, label smoothing and
  bias-free excitation layers (Sec. 6, p. 8)
- A4: run times are those of the stated server setups and 2017-era libraries (reader's
  inference, Sec. 4, p. 4)

## Claims

- C1: SE blocks lower single-crop ImageNet error for every architecture in Table 2, residual or
  not (e.g. ResNet-50 top-5 7.48 to 6.62%, near ResNet-101's 6.52% at half the GFLOPs)
  [A1, A2] (Sec. 5.1, Table 2, p. 5, p. 6)
- C2: for mobile nets SE lowers top-1 error by 3.1 points on 1.0 MobileNet-224 and 1.6 on
  ShuffleNet 1× (g=3), for 3 and 2 more MFLOPs and 0.5M and 0.6M more parameters
  [A1, A2] (Sec. 5.1, Table 3, p. 6)
- C3: at r=16, SE-ResNet-50 costs about 3.87 GFLOPs against 3.86, a 0.26% increase
  [] (Sec. 4, p. 4)
- C4: measured time: a forward and backward pass at minibatch 256 on 8 Titan X GPUs takes 209 ms
  against ResNet-50's 190 ms; CPU inference on a 224×224 image takes 167 ms against 164 ms
  [A4] (Sec. 4, p. 4)
- C5: SE adds about 2.5M parameters to ResNet-50's about 25M (about 10%), mostly in the final
  stage; dropping that stage's SE blocks costs under 0.1% top-5 error and cuts the increase to
  about 4% [A1] (Sec. 4, pp. 4-5)
- C6: error is robust to the reduction ratio (r = 2, 4, 8, 16: top-1 22.25-22.29%, parameters
  45.7M down to 28.1M; r=32: 22.72%, 26.9M; no SE: 23.30%, 25.6M), and r=16 balances accuracy and
  size [A1, A3] (Sec. 6.1, Table 10, p. 8)
- C7: average pooling squeezes slightly better than max pooling (top-1 22.28 vs 22.57%)
  [A1, A3] (Sec. 6.2, Table 11, p. 8, p. 9)
- C8: the sigmoid matters: tanh gives 23.00% top-1 and ReLU 23.47% (worse than the baseline's
  23.30%) against sigmoid's 22.28% [A1, A3] (Sec. 6.3, Table 12, pp. 8-9)
- C9: SE helps in stage 2, 3 or 4 alone (top-1 23.03, 23.04, 22.68% vs 23.30%) and the gains
  combine (all: 22.28%) [A1, A3] (Sec. 6.4, Table 13, p. 9)
- C10: placement is fairly robust if SE comes before the branch aggregation: standard, pre and
  identity-branch variants get 22.28, 22.23, 22.20% top-1, after the summation 22.78%
  [A1, A3] (Sec. 6.5, Table 14, p. 9)
- C11: SE placed after the 3×3 conv inside the residual unit gives similar error (22.48/6.02 vs
  22.28/6.03%) with fewer parameters (25.8M vs 28.1M) [A1, A3] (Sec. 6.5, Table 15, p. 9)
- C12: global pooling matters: the same extra layers without it (NoSqueeze) get 22.93% top-1 at
  4.27 GFLOPs against SE's 22.28% at 3.87 [A1, A3] (Sec. 7.1, Table 16, pp. 9-10)
- C13: excitations are nearly class-agnostic in early blocks, class-specific deeper, and close to
  saturated or class-independent in the last two blocks of SE-ResNet-50
  [A1] (Sec. 7.2, Fig. 6, p. 10, p. 11)
- C14: SE versions have lower error than the "original" column for all four architectures tried on
  each of CIFAR-10 and CIFAR-100; that column is not described as a re-run, so the gap may include
  implementation differences [A1] (Sec. 5.1, Table 4, Table 5, p. 7)
- C15: on Places365, SE-ResNet-152 gets 11.01% top-5 error against ResNet-152's 11.61%
  [A1, A2] (Sec. 5.2, Table 6, p. 7)
- C16: in Faster R-CNN on COCO minival, SE-ResNet-50 and -101 trunks raise AP from 38.0 to 40.4
  and 39.9 to 41.9 [A1] (Sec. 5.3, Table 7, p. 7)
- C17: an ensemble of SENets won ILSVRC 2017 classification with 2.251% test top-5 error, about
  25% relatively better than 2016's 2.991%; SENet-154 alone gets 18.68/4.47% at a 224 crop
  [A1] (Sec. 1, Sec. 5.4, Table 8, p. 2, p. 7, p. 8)

## Implementation notes

- Excitation biases: dropped for ResNet ablations as that "facilitates the modelling of channel
  dependencies"; whether the Table 2 and 3 models had them is not stated (source: Sec. 6, p. 8).
- The CPU used for C4, its thread count and the libraries are not named; the paper expects the
  overhead to shrink with better library support for global pooling and small inner products
  (source: Sec. 4, p. 4).
- No phone, mobile GPU or NPU time is measured here. Other notes have phone-CPU figures: a slowdown
  for ShuffleNet and ShuffleNet V2, and no discernible latency cost for narrow SE in MobileNetV3
  (source: [[zhang2018shufflenet#C9]], [[ma2018shufflenet#C13]], [[howard2019mobilenetv3#C15]]).
- Where SE sits in MobileNet and ShuffleNet units is only said to follow similar schemes
  (source: Sec. 3.3, p. 4).
- SENet-154 details (halved first 1×1 channels, 3×3 stem, dropout 0.2, label smoothing, batch
  2048) (source: App. p. 11, App. p. 12).
- Authors' code and models: github.com/hujie-frank/SENet (source: Abstract); not read.

## Limitations / open questions

- A single reduction ratio everywhere may not be optimal (Sec. 6.1, p. 8).
- Mobile-net results use a long schedule (about 400 epochs); how much of the gain a shorter one
  keeps is not reported (reader's observation; Sec. 5.1, p. 6).
- The CPU timing is for a 3.86 GFLOP network, where the pooled branch is a small share; it says
  little about tiny networks (reader's inference).
- Open question: does SE improve return for a small game policy enough to pay for its latency?

## Related

- uses [[he2016deep]]: ResNet is the main host and ablation backbone.
- related [[zhang2018shufflenet]]: a mobile host of SE here; that paper reports SE's phone slowdown.
- related [[howard2017mobilenets]]: the other mobile host.
- related [[simonyan2015very]]: VGG-16 host.
- related [[tan2019mnasnet]]: the concurrent search work cited as using SE blocks as search units.
- related [[vaswani2017attention]]: cited among attention mechanisms.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
