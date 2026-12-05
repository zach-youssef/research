---
id: he2016deep
title: Deep Residual Learning for Image Recognition
authors: [Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun]
year: 2016
venue: CVPR 2016 (arXiv v1 read)
url: https://arxiv.org/abs/1512.03385
arxiv: 1512.03385
doi:
pdf_sha256: 1e0651b6810ecba34a3dbc5b5b0209226f889004607c1f203540a48d64e5a93a
tags: [convolutional-network, resnet, residual-connections, image-classification, object-detection, batch-normalisation, supervised-pretraining]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Deep Residual Learning for Image Recognition

<!-- Copy read: arXiv v1 (a tech report with appendices A-C, 12 pages), not the CVPR version.
Licence: arXiv's non-exclusive distribution licence; the note paraphrases and copies no figures. -->

## TL;DR

ResNet: stacked layers learn a residual added to an identity shortcut, so nets of 100+ layers train.
ImageNet: ensemble 3.57% top-5 test error (ILSVRC 2015 winner), single ResNet-152 4.49% validation;
swapping VGG-16 for ResNet-101 in Faster R-CNN raises COCO mAP@[.5,.95] from 21.2 to 27.2.

## Problem

Past some depth, adding layers to a plain net raises training error as well as test error (the
degradation problem), although a deeper net could copy the shallower one with identity layers, so
the solver is failing to find such solutions; normalised initialisation and BN had already dealt with
non-convergence from vanishing gradients (Sec. 1, pp. 1-2, Fig. 1).

## Method

- Block: y = F(x, {Wi}) + x, with F two or three conv layers; ReLU after the addition. When shape
  changes, either zero-pad channels (option A) or use a 1×1 projection (B), at stride 2
  (Eq. 1, Eq. 2, Sec. 3.2-3.3, pp. 3-4).
- ImageNet stack on 224×224: 7×7 64-channel conv stride 2 (112), 3×3 max pool stride 2, then four
  stages at 56, 28, 14, 7 px, then global average pool, 1000-way FC, softmax. A stage that halves the
  map doubles the channels; downsampling is by stride-2 convolution in the first block of stages 3-5
  (Sec. 3.3, p. 3, Table 1, p. 5).
- Blocks per stage, and FLOPs (multiply-adds) (Table 1, p. 5):
  - ResNet-18: 2, 2, 2, 2 basic blocks (3×3, 3×3; 64-512 channels), 1.8G;
  - ResNet-34: 3, 4, 6, 3 basic blocks, 3.6G;
  - ResNet-50: 3, 4, 6, 3 bottleneck blocks (1×1, 3×3, 1×1; 64/256 up to 512/2048), 3.8G;
  - ResNet-101: 3, 4, 23, 3 bottleneck blocks, 7.6G;
  - ResNet-152: 3, 8, 36, 3 bottleneck blocks, 11.3G.
- Bottleneck block: 1×1 reduces channels, 3×3 works on the narrow map, 1×1 restores (Fig. 5, p. 6).
- Normalisation: batch normalisation after every convolution, before activation; no dropout
  (Sec. 3.4, p. 4).
- There is no decoder or upsampling path. Shortcuts connect a block's input to its output within the
  encoder (Fig. 3, p. 4).
- Objective and data: 1000-class softmax classification on ImageNet 2012 (1.28M train, 50K val, 100K
  test), trained from scratch (Sec. 3.4, Sec. 4.1, p. 4).
- Training: shorter side sampled in [256, 480], 224 crops with flips, per-pixel mean subtraction,
  AlexNet colour augmentation; SGD batch 256, learning rate 0.1 divided by 10 on plateaus, up to
  600K iterations, weight decay 1e-4, momentum 0.9 (Sec. 3.4, p. 4).
- Test: 10-crop for comparisons; best results dense (fully convolutional) over shorter sides
  {224, 256, 384, 480, 640} (Sec. 3.4, p. 4).
- CIFAR-10 nets: 6n+2 layers on 32×32 inputs, 16/32/64 filters at 32/16/8, option A shortcuts
  (Sec. 4.2, p. 7).
- Detection: Faster R-CNN with layers up to stride 16 (conv1 to conv4_x, 91 conv layers in
  ResNet-101) shared, conv5_x applied per region; BN statistics fixed after pretraining
  (App. A, p. 10).

## Assumptions

- A1: The network is trained supervised from scratch on large labelled natural-image classification
  data (ImageNet 2012, 1000 classes, 1.28M images) (Sec. 4.1, p. 4)
- A2: Every convolution is followed by batch normalisation, trained with SGD on large mini-batches
  (256 on ImageNet) (Sec. 3.4, p. 4)
- A3: The residual function and shortcut have matching dimensions, or a pad or projection matches
  them (Sec. 3.2, p. 3)
- A4: Test images share the training label set and distribution (reader's inference, Sec. 4.1, p. 4)
- A5: Evaluation uses 10 crops or dense multi-scale averaging, not one 224 crop (Sec. 3.4, p. 4)
- A6: CIFAR-10 setting: 32×32 images, 50K training, thin nets, pad-and-crop augmentation, no dropout
  or maxout (Sec. 4.2, pp. 7-8)
- A7: Downstream tasks fine-tune the ImageNet-pretrained weights on labelled target data (App. A,
  p. 10, App. B, p. 11, App. C, p. 12)
- A8: Detection and localisation use inputs much larger than 224 (shorter side 600 for COCO and VOC
  baselines) or dense multi-scale testing (App. B, p. 10, App. C, p. 12)

## Claims

- C1: Plain nets degrade with depth: on ImageNet the 34-layer plain net has higher training error
  than the 18-layer one throughout and 28.54 vs 27.94% top-1 validation error (10-crop); more
  iterations (3×) do not remove it, and bottleneck plain nets show it too
  [A1, A2, A4, A5] (Table 2, Fig. 4, footnote 3, footnote 4, pp. 5-6)
- C2: With parameter-free shortcuts the order reverses: ResNet-34 25.03 vs ResNet-18 27.88% top-1,
  3.5 points better than plain-34, with lower training error
  [A1, A2, A3, A4, A5] (Table 2, Fig. 4, Sec. 4.1, pp. 5-6)
- C3: At 18 layers plain and residual nets are about equally accurate (27.94 vs 27.88%), but the
  ResNet converges faster early on [A1, A2, A3, A4, A5] (Table 2, Sec. 4.1, pp. 5-6)
- C4: The degradation is unlikely to come from vanishing gradients, since with BN forward variances
  and backward gradient norms stay healthy; the authors conjecture exponentially low convergence
  rates and leave the cause for later work [A1, A2] (Sec. 4.1, p. 5)
- C5: Shortcut type matters little: ResNet-34 top-1/top-5 is 25.03/7.76 (A, zero-pad), 24.52/7.46
  (B, projection where dimensions grow), 24.19/7.40 (C, all projections), all far better than
  plain-34's 28.54/10.02, so projections are not needed against degradation
  [A1, A2, A3, A4, A5] (Table 3, Sec. 4.1, p. 6)
- C6: Identity shortcuts matter for bottleneck blocks' cost: replacing them with projections would
  double time complexity and model size [A3] (Sec. 4.1, p. 6)
- C7: Deeper bottleneck nets are more accurate: 10-crop top-1/top-5 of ResNet-50 22.85/6.71,
  ResNet-101 21.75/6.05, ResNet-152 21.43/5.71; best single-model (Table 4) values 20.74/5.25,
  19.87/4.60, 19.38/4.49 [A1, A2, A3, A4, A5] (Table 3, Table 4, Sec. 4.1, pp. 6-7)
- C8: ResNet-152 (11.3G FLOPs) is cheaper than VGG-16/19 (15.3/19.6G), and the 34-layer net (3.6G)
  costs 18% of VGG-19 [] (Sec. 3.3, p. 3, Sec. 4.1, p. 7)
- C9: An ensemble of six models of different depth gets 3.57% top-5 test error, first in ILSVRC 2015
  classification, vs 4.82% for BN-inception's ensemble
  [A1, A2, A3, A4, A5] (Table 5, Sec. 4.1, pp. 6-7)
- C10: On CIFAR-10, plain nets get worse with depth, while ResNets improve: test error 8.75 (20),
  7.51 (32), 7.17 (44), 6.97 (56), 6.43% (110 layers, 1.7M parameters; mean 6.61 ± 0.16 over 5 runs)
  [A2, A3, A6] (Table 6, Fig. 6, Sec. 4.2, pp. 7-8)
- C11: The 110-layer CIFAR net needs a warm-up at learning rate 0.01 to start converging promptly;
  at 0.1 it starts only after several epochs but reaches similar accuracy
  [A2, A6] (Sec. 4.2, footnote 5, p. 7)
- C12: Residual layer responses have smaller standard deviations than plain ones, and smaller still
  in deeper ResNets, so each layer changes the signal less [A2, A6] (Fig. 7, Sec. 4.2, p. 8)
- C13: A 1202-layer ResNet optimises without difficulty (training error under 0.1%) but tests worse
  than the 110-layer one (7.93%), which the authors attribute to overfitting
  [A2, A3, A6] (Sec. 4.2, Table 6, pp. 7-8)
- C14: Replacing VGG-16 with ResNet-101 in the same Faster R-CNN raises mAP: VOC 2007 73.2 to 76.4,
  VOC 2012 70.4 to 73.8, COCO val @.5 41.5 to 48.4 and @[.5,.95] 21.2 to 27.2 (28% relative)
  [A1, A7, A8] (Table 7, Table 8, Sec. 4.3, p. 8)
- C15: Detection add-ons on COCO val (@.5 / @[.5,.95]): baseline 48.4/27.2, box refinement
  49.9/29.9, context 51.1/30.0, multi-scale testing 53.8/32.5; on test-dev a trainval single model
  gets 55.7/34.9 and a 3-net ensemble 59.0/37.4 [A1, A7, A8] (Table 9, App. B, pp. 10-11)
- C16: With COCO pretraining and the add-ons, VOC 2007 and 2012 mAP reach 85.6 and 83.8
  [A1, A7, A8] (Table 10, Table 11, p. 11)
- C17: ImageNet detection test mAP is 58.8 (single) and 62.1 (3-model ensemble)
  [A1, A7, A8] (Table 12, App. B, p. 11)
- C18: ImageNet localisation: per-class region proposals with ResNet-101 cut ground-truth-class
  centre-crop error from VGG's 33.1 to 13.3%; the ensemble gets 9.0% top-5 test error, 64% less than
  VGG's 25.3% [A1, A7, A8] (Table 13, Table 14, App. C, p. 12)
- C19: Residual-net entries also won first place in COCO 2015 segmentation; the paper gives no
  segmentation numbers [A1, A7] (Abstract, Sec. 4.3, p. 1, p. 8)

## Implementation notes

- Weights are initialised as in He et al.'s PReLU paper (reference 13), not restated here
  (source: Sec. 3.4, p. 4)
- Which convolution of a bottleneck block carries the stride 2 isn't stated; released
  implementations differ (the first 1×1 or the 3×3) (source: assumption)
- Theoretical receptive field after stage 5, computed from Table 1 with stride 2 on the first 3×3 of
  stages 3-5: 435 px for ResNet-18 and 899 px for ResNet-34, output stride 32; the paper gives none
  (source: assumption)
- Cost at 320×320: about 2.04× the 224 FLOPs of Table 1, so about 3.7G (18), 7.3G (34), 7.8G (50),
  15.5G (101) and 23G (152), ignoring the classifier (source: assumption)
- The global average pool lets the same weights take other input sizes, as the multi-scale test does
  (source: Sec. 3.4, p. 4)
- For dense features at stride 16, keep conv1 to conv4_x as shared layers (source: App. A, p. 10)

## Limitations / open questions

- Why plain deep nets optimise badly is left unexplained (Sec. 4.1, p. 5)
- The 1202-layer net overfits CIFAR-10; stronger regularisation is future work (Sec. 4.2, p. 8)
- ImageNet depth comparisons are single runs without seed spread (reader's observation).
- BN statistics are frozen from ImageNet during detection fine-tuning, mainly to save memory, so
  adapting them to a new domain is not studied (App. A, p. 10)
- Open question: nothing measures what the features keep or discard (content or texture/style), and
  no non-photographic domain is tested.
- Open question: only an encoder is built; reconstruction from these features is not studied.

## Related

- extends [[simonyan2015very]]: keeps VGG's mostly-3×3 design rules, adds shortcuts and BN, and goes
  to 152 layers at lower FLOPs.
- uses [[krizhevsky2012imagenet]]: its colour augmentation and 10-crop testing (Sec. 3.4, p. 4).
- related [[nair2022r3m]]: R3M trains a ResNet encoder from egocentric video for robot control.
- related [[hansen2023pretraining]]: in its control tasks pretrained ResNet representations are
  easier to fine-tune than a ViT one ([[hansen2023pretraining#C10]]).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
