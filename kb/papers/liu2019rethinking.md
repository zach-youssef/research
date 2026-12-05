---
id: liu2019rethinking
title: Rethinking the Value of Network Pruning
authors: [Zhuang Liu, Mingjie Sun, Tinghui Zhou, Gao Huang, Trevor Darrell]
year: 2019
venue: ICLR 2019 (arXiv v2 read)
url: https://arxiv.org/abs/1810.05270
arxiv: 1810.05270
doi:
pdf_sha256: aa8ff5e5090599d1fae90b795089ee05301fe8990d7fd50347f3ff620adbb733
tags: [model-compression, pruning, structured-pruning, unstructured-pruning, lottery-ticket, architecture-search, baselines]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Rethinking the Value of Network Pruning

## TL;DR

For structured pruning, training the pruned architecture from random weights matches or beats pruning
and fine-tuning, so the architecture matters more than inherited weights. Unstructured pruning is
mixed (fine-tuning wins on ImageNet), and lottery tickets help only at a low rate (warmup untested).

## Problem

The usual pipeline (train large, prune, fine-tune) rests on two beliefs: that a large model is needed
first, and that the inherited weights beat training the small model from scratch. The authors suspect
weak scratch baselines (hyperparameters, augmentation, training budget) (Sec. 1, pp. 1-2).

## Method

- Two kinds of target: predefined (a human sets per-layer ratios) and automatic (the algorithm picks
  them); unstructured pruning counts as automatic (Fig. 2, p. 2, Sec. 3, pp. 3-4).
- Methods: L1-norm filter pruning, ThiNet, regression-based reconstruction, Soft Filter Pruning
  (predefined); Network Slimming, Sparse Structure Selection (automatic); magnitude weight pruning of
  Han et al. 2015 (unstructured, conv layers only) (Sec. 3, p. 4, Sec. 4.3, p. 7).
- Scratch-E trains the pruned model for the large model's epochs; Scratch-B for its computation budget
  (on ImageNet at most double the epochs) (Sec. 3, p. 4).
- SGD with Nesterov momentum, stepwise decay; fine-tuning at the lowest rate; CIFAR 160 epochs and 40
  to fine-tune, ImageNet 90 and 20; CIFAR results over 5 seeds (Sec. 3, pp. 4-5).
- Accuracy is reported; where frameworks differ (ThiNet, regression), as the drop from each side's own
  unpruned model (Sec. 3, p. 5, Table 2, p. 6).

## Assumptions

- A1: Image classification on CIFAR-10, CIFAR-100 or ImageNet with VGG, ResNet or DenseNet families (Sec. 3, p. 4).
- A2: Training data and a training budget comparable to the large model's are available for the small model (Sec. 3, p. 4, Sec. 7, p. 13).
- A3: Standard supervised training: SGD with Nesterov momentum, stepwise decay, standard augmentation (Sec. 3, p. 5).
- A4: The comparison is from the same pruned architecture; for automatic methods the large model is still trained to find it (Sec. 1, p. 2).
- A5: Unstructured pruning is applied to convolution weights only, in networks whose only FC layer is the last (Sec. 4.3, p. 7).

## Claims

- C1: L1-norm filter pruning (7 pruned models, CIFAR-10 and ImageNet ResNet-34): Scratch-B is above fine-tuned in all 7, Scratch-E in 5 of 7 (below by 0.01 and 0.13 points on ResNet-56-A and B) [A1, A2, A3, A4] (Table 1, p. 5).
- C2: ThiNet on ImageNet: Scratch-B loses less accuracy than fine-tuning for all 6 pruned models (e.g. VGG-Conv +0.21 against -1.23; VGG-Tiny -11.58 against -11.61); Scratch-E is better only for the 3 ResNet-50 models [A1, A2, A3, A4] (Table 2, p. 6).
- C3: Regression-based channel pruning on ImageNet: Scratch-B drops 0.51 (VGG-16-5x) and 1.07 (ResNet-50-2x) points against 2.67 and 3.25 fine-tuned [A1, A2, A3, A4] (Table 3, p. 6).
- C4: Network Slimming: Scratch-B beats fine-tuned in 8 of 10 CIFAR settings and on ImageNet VGG-11 (71.18 against 68.62); Scratch-E is slightly worse than fine-tuned on CIFAR but mostly within the standard deviation [A1, A2, A3, A4] (Sec. 4.2, Table 4, p. 6).
- C5: Residual-block pruning (Sparse Structure Selection, ResNet-50 to 41, 32, 26 layers): Scratch-B 76.17, 74.67, 73.41 against 75.44, 74.18, 71.82 pruned [A1, A2, A3, A4] (Table 5, p. 7).
- C6: Soft Filter Pruning: Scratch-B beats the pruned model in 14 of 15 settings without pretraining and all 3 with it [A1, A2, A3, A4] (App. A, Table 10-11, p. 17).
- C7: Unstructured pruning on CIFAR: Scratch-B is at least close to fine-tuned up to 80% pruned; at 95% fine-tuning wins in some cases (DenseNet-BC-100 CIFAR-100: 73.67 against 72.57) and loses in others (VGG-19 CIFAR-100: 70.22 against 72.08) [A1, A2, A3, A4, A5] (Sec. 4.3, Table 6, p. 7).
- C8: Unstructured pruning on ImageNet: Scratch-B is below fine-tuned in 3 of 4 settings (VGG-16 60%: 73.42 against 73.63; ResNet-50 30%: 75.70 against 76.06; 60%: 74.91 against 76.09) and above for VGG-16 30% (74.02 against 73.68); Scratch-E is below in all 4 [A1, A2, A3, A4, A5] (Table 6, p. 7).
- C9: At aggressive ratios (80-95%) scratch training beats fine-tuning by more, e.g. Network Slimming PreResNet-56 at 80%: 88.65 against 74.66; L1 pruning ResNet-56 at 90%: 91.93 against 89.17 [A1, A2, A3, A4] (App. C, Table 13-14, p. 18).
- C10: Fine-tuning for 80 or 160 epochs instead of 40 gives negligible gains, sometimes small losses (L1 pruning, CIFAR-10) [A1, A3] (App. D, Table 16, p. 19).
- C11: With the large model's schedule extended from 160 to 300 epochs, scratch training is still at least on par with fine-tuning [A1, A2, A3, A4] (App. E, Table 17, p. 19).
- C12: ResNet-34 L1-pruned backbones in Faster R-CNN on PASCAL VOC 07: pretraining the small model from scratch gives mAP 71.90 (A) and 71.68 (B, Scratch-E) against 71.47 and 70.84 for pruning on classification and 70.99 and 69.62 for pruning after transfer [A1, A2, A3, A4] (App. B, Table 12, p. 18).
- C13: Network Slimming's architectures, trained from scratch, reach the accuracy of uniformly channel-pruned VGG-16 with 5x fewer parameters (CIFAR-10); magnitude-pruned sparsity patterns are likewise much better than uniform random sparsity there [A1, A3] (Sec. 5, Fig. 3, p. 8).
- C14: On PreResNet and DenseNet the pruned architectures are sometimes not significantly better than uniform pruning, which goes with near-uniform sparsity across stages [A1, A3] (Sec. 5, Fig. 5, p. 9, App. G, pp. 20-21).
- C15: Per-stage patterns from pruned VGG networks can design new ones that do about as well as pruned ones, and patterns from VGG-16 on CIFAR-10 transferred to VGG-19 on CIFAR-100 beat uniform pruning by much [A1, A3] (Sec. 5, Fig. 6, pp. 9-10).
- C16: Unstructured lottery tickets on CIFAR-10 (VGG-16, ResNet-50): the original initialisation beats random only at initial rate 0.01 (all 10 one-shot settings); at 0.1 the two are on par [A1, A3, A5] (Sec. 6, Fig. 7, p. 11, Table 9, p. 12).
- C17: For L1-filter-pruned networks the winning-ticket initialisation is on par with random at both rates 0.1 and 0.01 [A1, A3] (Sec. 6, Table 8, p. 11).
- C18: Rate 0.01 gives lower accuracy than 0.1 (unpruned VGG-16 92.69 against 93.76, ResNet-50 91.06 against 93.48), so the winning ticket's gain appears only in the weaker setting [A1, A3] (Table 9, p. 12).
- C19: Pruning and fine-tuning can still be much faster than scratch training when a pretrained large model exists and training budget is small, or many sizes are wanted [A1] (Sec. 7, p. 13).

## Implementation notes

- Random initialisation follows He et al. 2015 (source: Sec. 3, p. 5)
- For unstructured scratch training the Gaussian initialisation's standard deviation is rescaled by the layer's non-zero count; the authors saw no gain from it (source: Sec. 4.3, p. 7)
- Scratch-B extends the learning-rate decay schedule in proportion to the epochs (source: Sec. 3, p. 4)
- Full settings are in the authors' code (source: Sec. 3, p. 5, https://github.com/Eric-mingjie/rethinking-network-pruning, not read)
- For a small distilled game player, the matching baseline is the same narrow network distilled from the teacher from random weights with a full budget (source: assumption)

## Limitations / open questions

- No latency, throughput or energy is measured; the efficiency compared is accuracy at a given architecture, parameter count or FLOP budget (reader's observation).
- Unstructured sparse matrices give no compression or speed-up without dedicated hardware or libraries (cited, not tested) (Sec. 2, p. 3).
- Internal inconsistency: Sec. 4.1 says both ThiNet scratch variants almost always beat fine-tuning, with VGG-Tiny Scratch-E the only exception; Table 2 has Scratch-E below fine-tuned for all three VGG models (p. 5, p. 6).
- Why a low rate lets the original initialisation help is a guess: trained weights stay close to it (Sec. 6, p. 12).
- The lottery-ticket test uses the initial weights, not weights from early in training, CIFAR-10 only, and no learning-rate warmup (reader's observation, Sec. 6, pp. 10-12).
- Open question: nothing covers distillation targets or reinforcement learning, where scratch training may need a teacher (reader's question).

## Related

- contradicts [[li2017pruning]]: the same L1-norm pruned CIFAR architectures do as well or better from scratch here
- related [[frankle2019lottery]]: agrees with its C7-C8 that rate 0.1 without warmup gives no gain over random initialisation; warmup untested here
- uses [[han2015connections]]: its magnitude pruning is the unstructured method tested
- related [[han2016compression]]: cited as the pipeline that builds on that pruning

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
