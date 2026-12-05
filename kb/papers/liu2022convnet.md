---
id: liu2022convnet
title: A ConvNet for the 2020s
authors: [Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining Xie]
year: 2022
venue: CVPR 2022 (arXiv v2 read)
url: https://arxiv.org/abs/2201.03545
arxiv: 2201.03545
doi:
pdf_sha256: 1fde2340370d0eb8045bda97fc94da7adb2a7abe8e6ded1a473d22475b945e1a
tags: [convolutional-network, convnext, vision-transformer, image-classification, object-detection, segmentation, robustness, supervised-pretraining]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# A ConvNet for the 2020s

<!-- Copy read: arXiv v2 (15 pages with appendices A-G). Licence: CC BY 4.0 (arXiv abstract page);
the note paraphrases and copies no figures. -->

## TL;DR

ConvNeXt: a ResNet modernised step by step with Vision Transformer training and design choices, using
only convolutions. It matches or beats Swin Transformers at equal FLOPs (82.1 vs 81.3% for the Tiny
size; up to 87.8% ImageNet-1K top-1 with 22K pretraining) and on COCO and ADE20K.

## Problem

Hierarchical Vision Transformers had overtaken ConvNets, and this was credited to self-attention, but
the comparisons mixed architecture with newer training recipes and design details. The paper asks how
much of the gap those account for (Sec. 1, pp. 1-2).

## Method

- Roadmap from ResNet-50 (and ResNet-200): modern training recipe, stage ratio (3,3,9,3), 4×4
  stride-4 "patchify" stem, depthwise convolution with width 64 to 96, inverted bottleneck, 7×7
  depthwise kernel moved to the top of the block, GELU, one activation and one normalisation per
  block, LayerNorm for BatchNorm, separate downsampling layers (Sec. 2, pp. 3-6, Fig. 2).
- Block: 7×7 depthwise conv (C), LN, 1×1 conv to 4C, GELU, 1×1 conv to C, added to the input
  (Fig. 4, p. 5). Layer Scale (init 1e-6) is applied in training (Sec. 3.1, p. 6).
- Downsampling: stem to 1/4, then between stages an LN and a 2×2 stride-2 conv; LN also after the
  stem and after global average pooling. Stage resolutions at 224: 56, 28, 14, 7 (Sec. 2.6, pp. 5-6,
  Table 9, p. 11). The backbone has no decoder or upsampling path.
- Variants, channels C and blocks B per stage (Sec. 3, p. 6):
  - T: (96,192,384,768), (3,3,9,3); S: same C, (3,3,27,3);
  - B: (128,256,512,1024), L: (192,384,768,1536), XL: (256,512,1024,2048), all (3,3,27,3).
- ConvNeXt-T: 4.5G FLOPs, 28.6M parameters (ResNet-50 4.1G, 25.6M; Swin-T 4.5G, 28.3M) (Table 9, p. 11).
- Objective and data: supervised classification, on ImageNet-1K (1.2M images, 1000 classes, 300
  epochs) or ImageNet-22K (21841 classes, about 14M images, 90 epochs) then 30 epochs of ImageNet-1K
  fine-tuning (Sec. 3.1, p. 6).
- Recipe: AdamW, base rate 4e-3, weight decay 0.05, batch 4096, cosine with warm-up, Mixup, CutMix,
  RandAugment, Random Erasing, stochastic depth, label smoothing, EMA (Sec. 3.1, p. 6, Table 5, p. 9).
- Isotropic variant: no downsampling, constant 14×14 resolution as in ViT, depths 18/18/36 at widths
  384/768/1024 (Sec. 3.3, p. 7).

## Assumptions

- A1: Pretraining is supervised classification on ImageNet-1K or ImageNet-22K labels (Sec. 3.1, p. 6)
- A2: All compared variants of the roadmap share one modern training recipe of about 300 epochs with
  strong augmentation and regularisation (Sec. 2.1, p. 3, App. A.1, p. 9)
- A3: Architectures are compared at similar FLOPs, in the stated 4.5G and 15G regimes or matched sizes
  (Sec. 2, p. 2, Sec. 3, p. 6)
- A4: Classification pretraining and fine-tuning inputs are natural photographs at 224 or 384 px
  (reader's inference, Sec. 3.1, p. 6)
- A5: Test images share the training label set and distribution, except in the robustness tests
  (reader's inference, Sec. 3.1, p. 6)
- A6: Speed and memory numbers are for the stated GPUs and software (V100, or A100 with TF32, PyTorch
  1.10 and channels-last) (Table 1, p. 7, App. E, p. 12)
- A7: Downstream results fine-tune the pretrained backbone on labelled COCO or ADE20K with the stated
  heads, schedules and a small hyperparameter sweep (Sec. 4, p. 8, App. A.3, p. 10)
- A8: The robustness tests run the ImageNet-1K-trained or fine-tuned classifiers directly on ImageNet-C,
  C-bar, A, R and Sketch, with no adaptation or extra fine-tuning (App. B, p. 10)

## Claims

- C1: The modern recipe alone lifts ResNet-50 from 76.1 to 78.8% top-1, so much of the gap to
  Transformers may be training technique [A1, A2, A4, A5] (Sec. 2.1, p. 3, Table 10, p. 11)
- C2: ResNet-50-regime roadmap, top-1 (3 seeds) / GFLOPs: baseline 78.82/4.09, stage ratio
  79.36/4.53, patchify stem 79.51/4.42, depthwise 78.28/2.35, wider 80.50/5.27, inverted bottleneck
  80.64/4.64, depthwise moved up 79.92/4.07, kernel 5 80.35/4.10, 7 80.57/4.15, 9 80.57/4.21, 11
  80.47/4.29, GELU 80.62/4.15, fewer activations 81.27/4.15, fewer norms 81.41/4.15, LN 81.47/4.46,
  separate downsampling 81.97/4.49; Swin-T 81.30/4.50 [A1, A2, A3, A4, A5] (Table 10, p. 11)
- C3: Larger kernels help up to 7×7 (79.9 to 80.6% from 3×3 to 7×7) and then saturate; in the
  ResNet-200 regime the gain already saturates at 5×5
  [A1, A2, A3, A4, A5] (Sec. 2.5, p. 5, App. C, pp. 10-11)
- C4: The ResNet-200 regime ends at 83.60% (15.35G) from a 81.14% baseline, against Swin-B 83.50%
  (15.43G) [A1, A2, A3, A4, A5] (Table 11, p. 11)
- C5: Adding 2×2 stride-2 downsampling layers diverges in training unless normalisation is added
  where resolution changes [A1, A2] (Sec. 2.6, pp. 5-6)
- C6: ImageNet-1K-trained top-1, ConvNeXt vs Swin at equal FLOPs: T 82.1 vs 81.3 (4.5G, 224), S 83.1
  vs 83.0 (8.7G), B 83.8 vs 83.5 (15.4G), B at 384 85.1 vs 84.5; ConvNeXt-L reaches 85.5 at 384.
  DeiT-S (4.6G) gets 79.8 and DeiT-B (17.6G) 81.8
  [A1, A2, A3, A4, A5] (Table 1, p. 7)
- C7: With ImageNet-22K pretraining ConvNeXt is on par or better than Swin: B 85.8 vs 85.2 (224) and
  86.8 vs 86.4 (384), L 86.6 vs 86.3 and 87.5 vs 87.3; XL reaches 87.8 at 384. ViT-B/16 and L/16 at
  384 (55.5G, 191.1G; 90-epoch AugReg numbers from personal communication) get 85.4 and 86.8,
  against ConvNeXt-B's 86.8 at 45.1G
  [A1, A3, A4, A5] (Table 1, p. 7)
- C8: V100 inference throughput is comparable or higher than Swin's (images/s: T 774.7 vs 757.9, B
  292.1 vs 286.6, B at 384 95.7 vs 85.1); on A100 the advantage is 34-49%
  [A3, A6] (Table 1, p. 7, Table 12, p. 12)
- C9: Isotropic ConvNeXt is on par with ViT at similar size and FLOPs at 224: S 79.7 vs 79.8 (4.3 vs
  4.6G), B 82.0 vs 81.8 (16.9 vs 17.6G), L 82.6 vs 82.6 (59.7 vs 61.6G), with less training memory
  (4.2 vs 4.9, 7.7 vs 9.1, 20.4 vs 22.5 GB) [A1, A3, A4, A5, A6] (Table 2, Sec. 3.3, p. 7)
- C10: ConvNeXt fine-tunes at other resolutions more simply than ViT or Swin, being fully
  convolutional with no patch size or position biases to adjust [] (Sec. 3.1, p. 6)
- C11: COCO box/mask AP is on par with or above Swin: Mask R-CNN T 46.2/41.7 vs 46.0/41.6; Cascade
  T 50.4/43.7 and S 51.9/45.0 equal Swin's, B 52.7/45.6 vs 51.9/45.0, 22K-pretrained B 54.0/46.9 vs
  53.0/45.8 and L 54.8/47.6 vs 53.9/46.7; XL 55.2/47.7 [A1, A3, A7] (Table 3, p. 8)
- C12: ADE20K mIoU (UperNet, multi-scale) is 46.7 vs 45.8 (T), 49.6 vs 49.5 (S), 49.9 vs 49.7 (B), and
  with 22K pretraining 53.1 vs 51.7 (B), 53.7 vs 53.5 (L), 54.0 (XL)
  [A1, A3, A7] (Table 4, p. 8)
- C13: Training uses less memory than Swin: Cascade Mask R-CNN with a B backbone peaks at 17.4 vs
  18.5 GB at 2 images per GPU [A3, A6, A7] (Sec. 4, p. 8)
- C14: ConvNeXt and Swin have a better accuracy-FLOPs trade-off than vanilla ViT because of local
  computation, which the authors credit to the ConvNet inductive bias rather than to self-attention
  [A1, A3] (Sec. 4, p. 8)
- C15: Without extra modules or fine-tuning, ImageNet-1K ConvNeXt-B vs Swin-B scores: ImageNet-C mCE
  46.8 vs 54.4 (lower is better), A 36.7 vs 35.8, R 51.3 vs 46.6, Sketch 38.2 vs 32.4; the robust
  RVT-B* gets 46.8, 28.5, 48.7, 36.0. At Tiny size RVT-S* beats ConvNeXt-T on all four
  [A1, A2, A3, A4, A8] (Table 8, App. B, p. 10)
- C16: With 22K pretraining at 384, ConvNeXt-XL reaches 69.3% on ImageNet-A, 68.2% on ImageNet-R,
  55.0% on ImageNet-Sketch (87.8% clean, mCE 38.8) [A1, A4, A8] (Table 8, App. B, p. 10)

## Implementation notes

- Initialisation is truncated normal (0.2); stochastic depth 0.1/0.4/0.5/0.5 for T/S/B/L on
  ImageNet-1K (source: Table 5, p. 9)
- Theoretical receptive field computed from the layer list (stem 4, each 7×7 block adds 6 strides,
  each 2×2 downsampling 1): about 1690 px for T and 3420 px for S to XL, far beyond a 224-320 px
  input; the paper gives none (source: assumption)
- Cost at 320×320 scales with pixel count, about 2.04× Table 1's 224 FLOPs: T about 9.2G, S 17.8G,
  B 31G (source: assumption)
- Code and configurations: the authors' repository, not read here
  (source: https://github.com/facebookresearch/ConvNeXt as printed on p. 1)
- The BN-based roadmap steps train without EMA, which severely hurts BatchNorm models
  (source: App. A.1, p. 9)

## Limitations / open questions

- The authors say ConvNets may suit some tasks and Transformers others, e.g. cross-attention for
  multimodal fusion, and discretised, sparse or structured outputs (App. F, p. 12)
- All design choices are adapted from Transformers or earlier ConvNet work; none is new (Sec. 2.6, p. 6)
- The stage ratio is not claimed optimal (Sec. 2.2, p. 3)
- Only the ResNet-50 regime has seed spread (3 seeds) (Table 10, p. 11)
- Open question: the ImageNet-R and Sketch scores are the nearest evidence on style change, but they
  are classification accuracies; nothing shows what the features keep or discard, and the paper does
  not describe those datasets' contents.
- Open question: there is no decoder or reconstruction objective; a conv-up path to the image is
  outside this paper.

## Related

- extends [[he2016deep]]: starts from ResNet-50/200 and modernises them, keeping residual stages.
- related [[simonyan2015very]]: replaces VGG's stacked 3×3 standard with 7×7 depthwise kernels.
- uses [[he2021masked]]: takes the supervised ViT-L baseline of the isotropic comparison from the
  MAE paper (Sec. 3.3, p. 7); [[he2021masked#C19]] reports IN-R and IN-Sketch too, the benchmarks of C15
  and C16.
- related [[krizhevsky2012imagenet]]: cited as the start of the ConvNet era; also used large kernels.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
