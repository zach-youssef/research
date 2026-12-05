---
id: tan2021efficientnetv2
title: "EfficientNetV2: Smaller Models and Faster Training"
authors: [Mingxing Tan, Quoc V. Le]
year: 2021
venue: ICML 2021 (arXiv v3 read)
url: https://arxiv.org/abs/2104.00298
arxiv: 2104.00298
doi:
pdf_sha256: 6a63e2954f0d80a77a9da50587dfdefdb185c51efc83319a215a9ec588016d57
tags: [convolutional-network, neural-architecture-search, efficient-architecture, compound-scaling, fused-mbconv, progressive-learning, image-classification, latency]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# EfficientNetV2: Smaller Models and Faster Training

<!-- Copy read: arXiv v3 (11 pages: main text pp. 1-9, references pp. 10-11; no appendix).
Licence: arXiv's non-exclusive distribution licence (abstract page); the note paraphrases and
copies no figures. -->

## TL;DR

Training-aware search with Fused-MBConv early layers and non-uniform scaling, plus progressive
training that raises image size and regularization together. EfficientNetV2-M matches EfficientNet-B7
(85.1% top-1) with 11x faster training and 57 against 170 ms on a V100. No phone timings.

## Problem

EfficientNet is parameter- and FLOPs-efficient but slow to train: very large images force small
batches, depthwise convolutions use accelerators poorly in early layers, and scaling every stage
equally is not the best use of capacity (Sec. 1, p. 2, Sec. 3.2, p. 3, p. 4).

## Method

- Fused-MBConv replaces MBConv's 1×1 expansion and 3×3 depthwise convolution with one regular 3×3
  convolution; SE and the 1×1 projection stay (Sec. 3.2, p. 3, Fig. 2).
- Training-aware NAS (Sec. 3.3, p. 4): stage-wise search over MBConv or Fused-MBConv, layer count,
  kernel 3×3 or 5×5 and expansion 1, 4 or 6, with EfficientNet's channel sizes; up to 1000 models of
  about EfficientNet-B4 size, about 10 epochs each. Reward `A·S^w·P^v` (accuracy, normalized
  training step time, parameters), `w = -0.07`, `v = -0.05`.
- EfficientNetV2-S (Table 4, p. 4), as block, stride, channels, layers: 3×3 convolution (2, 24, 1);
  Fused-MBConv1 (1, 24, 2); Fused-MBConv4 (2, 48, 4); Fused-MBConv4 (2, 64, 4); MBConv4 with SE 0.25
  (2, 128, 6); MBConv6 with SE (1, 160, 9); MBConv6 with SE (2, 256, 15); 1×1 convolution to 1280,
  pooling and classifier. All kernels 3×3.
- Scaling to M and L: compound scaling as in [[tan2019efficientnet]], with inference size capped at
  480 and extra layers put in later stages (Sec. 3.3, p. 4).
- Progressive learning (Sec. 4.2, p. 5, Alg. 1): `M` stages; stage `i` uses image size
  `S0 + (Se - S0)·i/(M-1)` and each regularization strength interpolated the same way (dropout rate,
  RandAugment magnitude, mixup ratio); weights carry over between stages.
- Settings for ImageNet (Table 6, p. 6), first to last stage: image size 128 to 300 (S) or 380 (M,
  L); RandAugment 5 to 15 / 20 / 25; mixup 0 to 0 / 0.2 / 0.4; dropout 0.1 to 0.3 / 0.4 / 0.5.

## Assumptions

- A1: Training speed is measured on TPUs (times normalized to 32 TPU cores) or a V100 GPU
  (Table 2, p. 3, Table 7, p. 7)
- A2: Inference latency is on a V100 GPU in FP16 at batch size 16, with the PyTorch Image Models
  codebase on one machine (Sec. 5.1, p. 6, Table 7, p. 7)
- A3: Accuracy comes from supervised image classification on ImageNet ILSVRC2012, with or without
  ImageNet21k pretraining as labelled (Sec. 5.1, p. 6, Sec. 5.2, p. 6)
- A4: The network's weights do not depend on the input size, as in convolutional networks, so they
  carry over between image sizes (Sec. 4.2, p. 5)
- A5: Training uses RandAugment, mixup and dropout whose strength can be varied, on image inputs
  (Sec. 4.2, p. 5)
- A6: Inference throughput for the scaled-down models is on a V100 in FP16 at batch size 128
  (Table 11, p. 9)

## Claims

- C1: Smaller training images speed training: EfficientNet-B6 at train size 380 against 512 runs 76
  against 42 images/s per TPUv3 core at batch 32 and 93 at batch 128 (512 runs out of memory), up to
  2.2x faster, and scores 84.6% against 84.3% [A1, A3] (Table 2, p. 3, Sec. 3.2, p. 3)
- C2: Depthwise convolutions have fewer parameters and FLOPs than regular ones but often cannot use
  modern accelerators fully [A1] (Sec. 3.2, p. 3)
- C3: In EfficientNet-B4, params (M) / FLOPs (B) / top-1 / TPU / V100 images/s: all MBConv 19.3 /
  4.5 / 82.8 / 262 / 155; Fused in stages 1-3 20.0 / 7.5 / 83.1 / 362 / 216; stages 1-5 43.4 / 21.3 /
  83.1 / 327 / 223; stages 1-7 132.0 / 34.4 / 81.7 / 254 / 206 [A1, A3] (Table 3, p. 3)
- C4: For one network, smaller images need weaker regularization: for one sampled model at 128, 192,
  300, the best RandAugment magnitudes are 5, 10, 15 (78.3, 81.6, 83.2% top-1, mean of 3 runs)
  [A3, A5] (Table 5, p. 5, Sec. 4.1, p. 5)
- C5: Trained directly on ImageNet, top-1 / params / FLOPs / V100 ms / train hours: V2-S 83.9 / 22M /
  8.8B / 24 / 7.1; V2-M 85.1 / 54M / 24B / 57 / 13; V2-L 85.7 / 120M / 53B / 98 / 24
  [A1, A2, A3] (Table 7, p. 7)
- C6: EfficientNet rows, same columns: B3 81.5 / 12M / 1.9B / 19 / 10; B4 82.9 / 19M / 4.2B / 30 /
  21; B5 83.7 / 30M / 10B / 60 / 43; B6 84.3 / 43M / 19B / 97 / 75; B7 84.7 / 66M / 38B / 170 / 139
  [A1, A2, A3] (Table 7, p. 7)
- C7: With ImageNet21k pretraining: V2-S 84.9%, M 86.2%, L 86.8%, XL 87.3% (208M parameters, 94B
  FLOPs), training in 9.0, 15, 26 and 45 hours [A1, A3] (Table 7, p. 7)
- C8: V2-M matches EfficientNet-B7's accuracy while training 11x faster on the same resources
  [A1, A3] (Sec. 5.1, p. 6, Table 7, p. 7)
- C9: V2-L(21k) beats ViT-L/16(21k) by 1.5 points (86.8 against 85.3) with 2.5x fewer parameters,
  3.6x fewer FLOPs and 6-7x faster training and inference [A1, A2, A3] (Sec. 5.2, p. 6, Table 7, p. 7)
- C10: At high accuracy, more pretraining data helps more than a bigger model: past 85% top-1,
  scaling the model overfits, while ImageNet21k pretraining adds accuracy [A3] (Sec. 5.2, p. 6, p. 8)
- C11: V2 has slightly better parameter and FLOPs efficiency than EfficientNet and up to 3x faster
  inference; V2-M is 0.6 points above ResNeSt with 2.8x faster inference [A2, A3]
  (Sec. 5.1, p. 6, Fig. 5, p. 7)
- C12: Under the same progressive training, EfficientNet-B7 against V2-M is 85.0 against 85.1%
  top-1, 66 against 55M parameters, 38 against 24B FLOPs, 54 against 13 h training and 170 against
  57 ms inference [A1, A2, A3] (Table 10, p. 8, Sec. 6.1, p. 8)
- C13: Small models without progressive learning, top-1 / params / FLOPs / V100 images/s: V1-B1
  79.0 / 7.8M / 0.7B / 2675 against V2-B0 78.7 / 7.4M / 0.7B / 5739; V1-B2 79.8 / 9.1M / 1.0B / 2003
  against V2-B1 79.8 / 8.1M / 1.2B / 3983; V1-B4 82.9 / 19M / 4.2B / 628 against V2-B3 82.1 / 14M /
  3.0B / 1693; V1-B5 83.7 / 30M / 9.9B / 291 against V2-S 83.6 / 24M / 8.8B / 901 [A3, A6]
  (Table 11, p. 9)
- C14: Progressive learning, baseline to progressive top-1 and training hours: ResNet-50 at 224
  78.1, 4.9 to 78.4, 3.5; ResNet-50 at 380 80.0, 14.3 to 80.3, 5.8; ResNet-152 at 380 82.4, 15.5 to
  82.9, 7.2; EfficientNet-B4 82.9, 20.8 to 83.1, 9.4; B5 83.7, 42.9 to 84.0, 15.2
  [A1, A3, A4, A5] (Table 12, p. 9)
- C15: The training speed-up from progressive learning is limited (1.4x) when the default image is
  small, as for ResNet-50 at 224, and larger for bigger inputs and models [A1, A4, A5]
  (Sec. 6.2, p. 9)
- C16: Adaptive regularization improves progressive resizing from 84.3 to 85.1% and random resizing
  from 83.5 to 84.2% (mean of 3 runs) [A3, A4, A5] (Table 13, p. 9, Sec. 6.3, p. 9)
- C17: Compared with EfficientNet, the searched network uses Fused-MBConv early, smaller expansion
  ratios (less memory access), 3×3 kernels with more layers, and drops the last stride-1 stage
  [A1] (Sec. 3.3, p. 4)
- C18: Transfer from ImageNet checkpoints, V2-L reaches 99.1 / 92.3 / 98.8 / 95.1% on CIFAR-10 /
  CIFAR-100 / Flowers / Cars (mean of 5 runs); EfficientNet-B7 98.9 / 91.7 / 98.8 / 94.7%
  [A3] (Table 8, p. 8, Sec. 5.3, p. 8)
- C19: Pretrained on ImageNet21k, EfficientNetV2 reaches 87.3% top-1, 2.0 points above ViT
  (ViT-L/16(21k), 85.3%), while training 5x-11x faster on the same computing resources
  [A1, A3] (Abstract, p. 1, Sec. 1, p. 2, Table 7, p. 7)
- C20: EfficientNetV2 is up to 6.8x smaller in parameters than previous models; Fig. 1b has V2
  83.9% / 24M against EfficientNet 84.3% / 43M, ResNet-RS 84.0% / 164M and DeiT/ViT 83.1% / 86M
  [A3] (Abstract, p. 1, Fig. 1, p. 1)

## Implementation notes

- ImageNet training: RMSProp decay and momentum 0.9, batchnorm momentum 0.99, weight decay 1e-5,
  350 epochs, batch 4096, learning rate warmed from 0 to 0.256 then ×0.97 every 2.4 epochs, EMA
  0.9999, stochastic depth survival 0.8 (source: Sec. 5.1, p. 6)
- Progressive learning runs 4 stages of about 87 epochs (source: Sec. 5.1, p. 6)
- ImageNet21k: 60 or 30 epochs with cosine decay, labels normalized to sum 1, then 15 epochs of
  fine-tuning on ILSVRC2012 (source: Sec. 5.2, p. 6)
- Inference image sizes of S, M and L are not listed; the training maximum is said to be about 20%
  below inference size (source: Table 6, Sec. 5.1, p. 6)
- The scaled-down V2-B0 to B3 are not specified beyond "EfficientNet compound scaling" of V2-S
  (source: Sec. 6.1, p. 8, Table 11, p. 9)
- Official code: https://github.com/google/automl/tree/master/efficientnetv2, not read here
  (source: Abstract, p. 1)

## Limitations / open questions

- All speed results are on TPUs or a V100; there are no CPU or phone measurements, so nothing here
  says Fused-MBConv or V2 is faster on a phone (reader's observation) (Table 7, p. 7).
- Fig. 1b gives EfficientNetV2 83.9% with 24M parameters and Table 8 gives S, M, L as 24M, 55M,
  121M (S at 83.2%), against 22M, 54M, 120M and 83.9% in Table 7 (p. 1, p. 7, p. 8).
- The 5x-11x training speed-up over ViT in the abstract compares with ImageNet21k-pretrained
  models; the introduction also quotes 3x-9x on ILSVRC2012 (p. 1, p. 2).
- In Table 11 the V2 model is less accurate than its V1 pair in three of four rows and equal in one,
  so the 2.0x to 3.1x throughput gains are not at equal accuracy (p. 9).
- The 87.3% model is V2-XL(21k), whose 45 training hours against ViT-L/16(21k)'s 172 are 3.8x,
  below the quoted 5x-11x (reader's arithmetic) (p. 1, p. 7).
- The 6.8x of C20 matches Fig. 1b's 164M over 24M, ResNet-RS against V2 (reader's arithmetic)
  (p. 1).
- Table 3's caption says stage {2, 3, 4} while its rows are named stages 1-3 (p. 3).
- The training-speed gains combine progressive learning and the new architecture; the paper
  separates them in its ablations (Sec. 5.1, p. 6, Sec. 6.1, p. 8).
- Open question: whether progressive image-size training helps a small single-game player distilled
  or trained from game frames is untested; its regularizers are image-classification augmentations.

## Related

- extends [[tan2019efficientnet]]: same backbone and compound scaling, with Fused-MBConv,
  training-aware search and non-uniform scaling.
- uses [[tan2019mnasnet]]: stage-based factorized search space and weighted-product reward.
- uses [[sandler2018mobilenetv2]]: the MBConv block.
- related [[he2016deep]]: ResNets test progressive learning.
- related [[ma2018shufflenet]]: also finds FLOPs and speed diverge, on other hardware (reader's
  link; this paper does not cite it).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
