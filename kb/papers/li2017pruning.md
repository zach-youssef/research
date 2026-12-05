---
id: li2017pruning
title: Pruning Filters for Efficient ConvNets
authors: [Hao Li, Asim Kadav, Igor Durdanovic, Hanan Samet, Hans Peter Graf]
year: 2017
venue: ICLR 2017 (arXiv v3 read)
url: https://arxiv.org/abs/1608.08710
arxiv: 1608.08710
doi:
pdf_sha256: 3fe8bb65ce2c33b48516415fdffe9d48f3f7365f2cc575824ba2d2cdcdd8b478
tags: [model-compression, pruning, structured-pruning, filter-pruning, convolutional-network, resnet, latency]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Pruning Filters for Efficient ConvNets

## TL;DR

Remove whole conv filters with the smallest L1 norm, then retrain once. The smaller dense network cuts
FLOPs by up to 34% (VGG-16) and 38% (ResNet-110) on CIFAR-10 near the original accuracy, with
inference time saved by 22-41% (Titan X, batch 128) and no sparse libraries.

## Problem

Magnitude pruning of single weights removes mostly FC parameters (90% of VGG-16's parameters but under
1% of its FLOPs) and leaves irregular sparsity that needs sparse libraries or special hardware to speed
up convolutions (Sec. 1, pp. 1-2).

## Method

- Score each filter by the sum of absolute kernel weights; remove the m smallest, their output feature
  maps and the matching kernels in the next layer, and copy the rest into a new smaller model
  (Sec. 3.1, p. 3). This removes m/n of the FLOPs of both layers i and i+1 (Sec. 3, p. 3).
- Per-layer sensitivity: prune each layer alone, measure validation accuracy, and prune sensitive
  layers less or not at all; one ratio per stage (Sec. 3.2, p. 4).
- Multi-layer selection: independent or greedy (ignore kernels of already removed maps) (Sec. 3.3, pp. 4-5).
  In ResNets the block's first layer is free to prune; the second follows the shortcut's selection (p. 5).
- Retraining: one-shot (prune many layers, then retrain) rather than layer-by-layer (Sec. 3.4, pp. 5-6).

## Assumptions

- A1: The network is a trained convolutional image classifier (VGG-16 or ResNet-56/110 on CIFAR-10, ResNet-34 on ImageNet) (Sec. 4, p. 6).
- A2: The pruned model is retrained from the inherited weights: learning rate 0.001, 40 epochs for CIFAR-10 and 20 for ImageNet (Sec. 4, p. 6).
- A3: Per-layer or per-stage pruning ratios and skipped layers are chosen by hand from a sensitivity analysis (Sec. 3.2, p. 4, Sec. 4.2, p. 8).
- A4: Filters are removed physically, so inference runs ordinary dense convolutions (App. 6.2, p. 13).
- A5: Wall-clock time is measured in Torch7 with cuDNN 5.1 on a Titan X (Pascal) at mini-batch 128 (App. 6.2, p. 13).

## Claims

- C1: VGG-16 on CIFAR-10 with half the filters removed from conv 1 and conv 8-13: FLOPs down 34.2%, parameters down 64.0%, error 6.75% to 6.60% [A1, A2, A3] (Table 1, p. 6, Table 2, p. 7).
- C2: ResNet-56: pruned-A 10.4% fewer FLOPs, 9.4% fewer parameters, error 6.96% to 6.90%; pruned-B 27.6% and 13.7%, 6.94% [A1, A2, A3] (Table 1, p. 6).
- C3: ResNet-110: pruned-A 15.9% fewer FLOPs, 2.3% fewer parameters, error 6.47% to 6.45%; pruned-B 38.6% and 32.4%, 6.70% [A1, A2, A3] (Table 1, p. 6).
- C4: ResNet-34 on ImageNet loses accuracy: A 15.5% fewer FLOPs, top-1 error 26.77% to 27.44%; B 24.2% fewer, 27.83%; C 7.5% fewer, 27.52% (parameters down 7.6%, 10.8%, 7.2%) [A1, A2, A3] (Table 1, p. 6).
- C5: Training the pruned architecture from scratch does worse than pruning and retraining: VGG-16-pruned-A 6.88% against 6.60%, ResNet-56-pruned-B 8.69% against 6.94%, ResNet-110-pruned-B 7.06% against 6.70% [A1, A2] (Table 1, p. 6).
- C6: GPU inference time over the test set falls; the authors call the saving close to the FLOP reduction, though ResNet-110-B differs widely: VGG-16-A 1.23 to 0.73 s (40.7% saved, 34.2% FLOPs), ResNet-56-B 1.31 to 0.99 s (24.4%, 27.6%), ResNet-110-B 2.38 to 1.86 s (21.8%, 38.6%), ResNet-34-B 36.02 to 22.93 s (36.3% recomputed from the times, 28.0% printed; 24.2%) [A4, A5] (Table 3, App. 6.2, p. 13).
- C7: Because filters are removed rather than masked, FLOPs and wall-clock time equal those of a model built with fewer filters, and no sparse library or special hardware is needed [A4] (Sec. 1, p. 2, App. 6.2, p. 13).
- C8: Pruning smallest-L1 filters beats random filters for most layers and ratios; pruning largest-L1 filters loses accuracy quickly (VGG-16, CIFAR-10) [A1] (Sec. 4.4, Fig. 8, p. 9).
- C9: Data-free L1 selection beats the activation criteria mean-mean, mean-L1, mean-L2 and var-L2; mean-std is as good or better up to 60% pruning, then drops faster [A1] (Sec. 4.5, pp. 9-10, Fig. 9).
- C10: L1 and L2 norms select about equally well; L1 is slightly better on conv 2 [A1] (App. 6.1, Fig. 10, p. 13).
- C11: Sensitivity differs by layer: in VGG-16 each 512-map conv layer, pruned alone, can drop at least 60% of filters without affecting accuracy; in ResNets the layers at or near stage changes are sensitive [A1] (Sec. 4.1, p. 7, Sec. 4.2, p. 8).
- C12: One-shot prune and retrain recovers accuracy for resilient layers with less than the original training time, but may fail when sensitive layers or large fractions are pruned; iterative pruning may do better at many more epochs [A1, A2] (Sec. 3.4, p. 6).
- C13: In ResNet-34, pruning the first layer of residual blocks reduces overall FLOPs more effectively than pruning the second, which is more sensitive [A1] (Sec. 4.3, pp. 8-9, Fig. 7).

## Implementation notes

- ResNet-56-B skips layers 16, 18, 20, 34, 38, 54 with stage ratios 60/30/10%; ResNet-110-B skips 36, 38, 74 with 50/40/30% (source: Sec. 4.2, p. 8)
- ResNet-34 A uses 30/30/30% and B 50/60/40% for the first three stages (source: Sec. 4.3, p. 8)
- Remove the following batch-norm weights with each pruned conv layer (source: Sec. 4, p. 6)
- For a small policy network, expect to redo the sensitivity analysis with game score in place of validation accuracy (source: assumption)

## Limitations / open questions

- Small pruning ratios on ResNets, and about 1 point of top-1 error for 24% FLOPs on ResNet-34 (Sec. 4.3, p. 8).
- Internal inconsistency: Table 3 prints 28.0% time saved for ResNet-34-B, but its times (36.02 and 22.93 s) give 36.3%; the other three rows recompute as printed (Table 3, p. 13).
- FLOP counts cover conv and FC layers only, not batch norm or other overheads (App. 6.2, p. 13).
- Scratch-training gives worse accuracy, which the authors suggest may reflect the difficulty of training a small-capacity network (Table 1, p. 6). The baselines' scratch-training schedule for this comparison is not detailed (reader's observation).
- Time is measured on one desktop GPU at batch 128; nothing on CPUs, phones or batch 1 (reader's observation, App. 6.2, p. 13).

## Related

- related [[han2016compression]]: unstructured weight pruning, which this paper argues does not speed up convolutions without sparse support

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
