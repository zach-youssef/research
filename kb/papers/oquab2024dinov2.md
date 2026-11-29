---
id: oquab2024dinov2
title: "DINOv2: Learning Robust Visual Features without Supervision"
authors: [Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Hervé Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, Piotr Bojanowski]
year: 2024
venue: TMLR 2024
url: https://arxiv.org/abs/2304.07193
arxiv: 2304.07193
doi:
pdf_sha256: 3add205547f3ece5fb1ac7a91720aa9fabf02d9cde29a096643ff022449f3e91
tags: [self-supervised, vit, dino, frozen-encoder, dense-features, foundation-model, distillation]
area: representation-learning
area2:
status: read
read: 2026-11-28
---

# DINOv2: Learning Robust Visual Features without Supervision

## TL;DR

Trains a ViT-g/14 (1.1B) with a DINO + iBOT + KoLeo recipe on LVD-142M, a retrieval-curated
142M-image set, and distills it into ViT-S/B/L/14. The frozen features beat OpenCLIP on most
image- and pixel-level benchmarks (linear ADE20k 49.0 mIoU, NYUd depth RMSE 0.344 for ViT-g/14).

## Problem

Self-supervised methods were mostly pretrained on curated ImageNet-1k; scaling to uncurated
data lowered feature quality (Sec. 1, p. 2). Text-guided pretraining loses pixel-level
information that captions don't carry (Sec. 1, pp. 1-2). The paper wants task-agnostic frozen
features at image and pixel level from images alone.

## Method

- Data: LVD-142M is built by embedding uncurated web images (1.2B after filtering), deduplicating
  with copy detection, and retrieving images close to curated datasets via k-means and
  nearest-neighbour search on a self-supervised ViT-H/16 embedding; no text or metadata (Sec. 3,
  Fig. 3, pp. 4-5, App. A, p. 29, Table 15, p. 30).
- Objective: DINO image-level loss on the class token plus iBOT masked-patch loss, with separate
  heads for the two, Sinkhorn-Knopp centering for the teacher, and a KoLeo regulariser (weight
  0.1) on the class tokens of the first global crop (Sec. 4, pp. 5-6, App. B.1, p. 29).
- Resolution: pretrain at 224 (large crops) and 98 (small crops), then a short phase at
  518x518 (Sec. 4, p. 6, Sec. 5, p. 6). The phase is 10k iterations with schedules compressed
  and a reduced base learning rate (App. B.2, p. 31).
- Efficiency: own FlashAttention variant (needs head dim a multiple of 64), sequence packing for
  mixed crop sizes, stochastic depth that skips dropped residuals, FSDP with fp16 reductions
  (Sec. 5, pp. 6-7).
- Small models are distilled from the frozen ViT-g/14 with the same loop (larger frozen teacher,
  EMA of the student as final model, no masking or stochastic depth, iBOT loss on the two global
  crops) (Sec. 5, p. 7).
- Models: ViT-S/B/L/g with patch size 14; distilled ones use an MLP FFN, scratch ones SwiGLU
  (Table 17, p. 31). Training: 625k iterations, AdamW, batch 2048 (distilled) or 3072 (scratch)
  (Table 16, p. 31).
- Evaluation: frozen features, linear probes (grid over lr, 1 or 4 last layers, with/without
  average-pooled patch tokens) (App. B.3, p. 31). Segmentation linear head predicts a low-res
  logit map from patch tokens, upsampled; "+ms" concatenates the last 4 layers, uses resolution
  640 and multiscale test-time augmentation (Sec. 7.4, p. 15). Depth heads: lin.1 (last layer
  + CLS, 4x bilinear upsampling, 256 bins), lin.4 (4 layers), DPT (Sec. 7.4, pp. 15-16).

## Assumptions

- A1: Features are frozen and read by linear or light heads (a linear layer, DPT, or a ViT-Adapter + Mask2Former head) (Sec. 7, p. 11).
- A2: Evaluation and pretraining images are natural photographs, mostly object- or scene-centric web images (Sec. 3, p. 4, Sec. 7, p. 11).
- A3: Patch size is 14 for all released models, so the token grid is (side / 14) squared (Table 17, p. 31).
- A4: The models evaluated here have no register tokens (reader's inference, Table 17, p. 31).
- A5: S, B and L models are distilled from ViT-g/14, not trained from scratch (Sec. 5, p. 7, Table 17, p. 31).

## Claims

- C1: LVD-142M (142,109,386 images) is assembled by deduplication and retrieval from 1.2B uncurated web images (744M after relative deduplication) without metadata, in under two days on 20 nodes of 8 V100-32GB [A2] (Sec. 3, p. 5, Table 15, p. 30, App. A.3, p. 29).
- C2: Adding recipe components to an iBOT baseline (ViT-L, ImageNet-22k) raises ImageNet-1k k-NN from 72.9 (iBOT) to 82.0 and linear from 82.3 to 84.5; LayerScale + stochastic depth lowers linear probing slightly but stabilises training [A2] (Table 1, p. 8).
- C3: Pretraining ViT-g/14 on LVD-142M vs ImageNet-22k: equal on ImageNet-1k (85.8 vs 85.9) but better elsewhere (ADE-20k 47.7 vs 46.6, Oxford-M 64.6 vs 62.5, iNat2018 82.3 vs 81.1); uncurated data (142M random images) is worse than LVD-142M on most benchmarks (e.g. Im-A 59.4 vs 73.9), with ADE-20k the exception (48.5 vs 47.7) [A2] (Table 2, p. 8, Sec. 6.2, p. 8).
- C4: Removing the iBOT masked-image-modelling term costs about 3 points on dense tasks (ADE-20k 44.2 vs 47.1) while the KoLeo term mainly helps retrieval (Oxford-M 55.6 vs 63.9) [A2] (Table 3, p. 9, Sec. 6.4, p. 9).
- C5: A ViT-L/14 distilled from ViT-g/14 beats the same model trained from scratch on all 12 benchmarks, and averages close to the teacher (e.g. segmentation 73.3 vs 73.4, depth RMSE 1.08 vs 1.00) [A2, A5] (Fig. 5, p. 10, Sec. 6.5, p. 9).
- C6: Training at 416 instead of 224 is about 3x more compute; a short high-resolution phase at the end of pretraining gives results close to full high-resolution training (ViT-L/16, ImageNet-1k), and a model trained only at 224 loses accuracy when probed at 512-768 while the 224-then-416 model does not [A1, A2] (Fig. 6, Sec. 6.6, p. 10).
- C7: ImageNet-1k linear top-1 of the frozen features (224 px): ViT-S/14 81.1, B/14 84.5, L/14 86.3, g/14 86.5 (k-NN 79.0, 82.1, 83.5, 83.5); g/14 matches or exceeds OpenCLIP ViT-G/14 (86.2) [A1, A2, A5] (Table 4, p. 12).
- C8: Frozen-feature linear semantic segmentation (ADE20k / Cityscapes / VOC mIoU), single-scale: ViT-S/14 44.3 / 66.6 / 81.1, ViT-g/14 49.0 / 71.3 / 83.0; with the +ms recipe ViT-S/14 reaches 47.2 / 77.1 / 82.6 [A1, A2, A3, A4, A5] (Table 10, p. 15, Sec. 7.4, p. 15).
- C9: Monocular depth RMSE with frozen features, NYUd (lin. 1 / lin. 4 / DPT): ViT-S/14 0.449 / 0.417 / 0.356, ViT-g/14 0.344 / 0.298 / 0.279; error falls monotonically with model size, and all sizes beat OpenCLIP ViT-G/14 (0.541 / 0.510 / 0.414) [A1, A2, A3, A4, A5] (Table 11, p. 16).
- C10: A depth probe trained on indoor NYUd transfers to outdoor SUN RGB-D (ViT-S/14 lin. 1 RMSE 0.477, g/14 0.402) [A1, A2, A3, A4, A5] (Table 11, p. 16, Sec. 7.4, p. 16).
- C11: Linear probes on frozen DINOv2-g features give plausible depth and segmentation on out-of-distribution inputs (paintings, drawings, animal photos), shown qualitatively only, no numbers [A1, A2] (Fig. 8, Sec. 7.5, p. 17).
- C12: The first PCA component of patch features, thresholded, separates the main object from the background, and the next components, computed across images of the same category, match object parts despite changes of pose or style (cartoon and drawn examples are among the images); an emergent property, qualitative [A2] (Fig. 1, p. 2, Fig. 9, p. 18, Sec. 7.5, pp. 17-18)
- C13: Fine-grained and instance-level frozen features: 12-benchmark linear average ViT-S/14 87.7, g/14 92.1 (OpenCLIP-G 91.9); Oxford-Hard retrieval mAP for ViT-S/14 43.2 [A1, A2, A5] (Table 8, p. 14, Table 9, p. 14).
- C14: Reproducing DINOv2-g takes about 22,016 A100-40GB GPU-hours (9.7 MWh, 3.7 tCO2eq); the whole project is estimated at 0.5k-1k tCO2eq, about 200k GPU-days [] (Table 14, p. 20, Sec. 9, p. 21).
- C15: Features show geographic and wealth bias: on Dollar Street ViT-g/14 accuracy is 74.0 for Africa vs 89.7 for Europe and 67.4 for low- vs 90.5 for high-income households (Table 12); the text states these gaps as 25.7% and 31.7% [A2] (Table 12, p. 19, Sec. 8.1, pp. 18-19).
- C16: Patch features matched across images (foreground detection, Euclidean-distance assignment, non-maximum suppression) link semantically similar regions of different objects (a plane's wing to a bird's), and are robust to style (image vs drawing) and large pose changes; qualitative only, no numbers [A2] (Fig. 10, p. 19, Sec. 7.5, p. 18)

## Implementation notes

- Patch size 14 means 224 px gives a 16x16 grid and 518 px a 37x37 grid (source: Sec. 4, p. 6 for the sizes; the grid sizes are the reader's arithmetic, so assumption).
- Positional-embedding interpolation to other test resolutions is not described in the paper, so a user must pick a method; the registers paper says that training interpolated the position embeddings from 16x16 to 7x7 for the small crops without antialiasing in the official code, and that it applied antialiasing in its own runs (source: [[darcet2024registers]]).
- Table 17 prints 18 blocks for the ViT-B/14 row (p. 31); a standard ViT-B has 12. Check the released code before relying on it (source: assumption).
- Parameter counts are given only for ViT-g (1.1B, Sec. 5, p. 6); the other sizes' counts are not stated (source: Sec. 5, p. 6).
- Released code and models, Apache 2.0: https://github.com/facebookresearch/dinov2 (source: Sec. 5, p. 6, footnote 1).
- The distilled S/B/L models are labelled as such in Table 16/17; no register variants are described here (source: Table 16, p. 31).

## Limitations / open questions

- Strong bias toward Western, wealthy households; labels for gender/skin-tone/age show no clear group bias in a limited test (Sec. 8, pp. 18-20).
- The linear segmentation head yields low-resolution maps (e.g. 32x32 for patch 16 at 512 px) and "cannot easily produce high-resolution segmentations" (Sec. 7.4, p. 15).
- Out-of-distribution results (paintings, drawings) are qualitative only (Sec. 7.5, p. 17).
- Open question: nothing is measured on synthetic or pixel-art images, or on objects of a few pixels; the benchmark objects are photographic and much larger.
- Open question: the paper doesn't state how features behave at resolutions other than 224 and 518 beyond Fig. 6's ViT-L/16 ImageNet-1k probe, nor how position embeddings are resized.
- Open question: later work ([[darcet2024registers]]) finds high-norm artifact tokens in the ViT-g model; this paper doesn't mention them.

## Related

- related [[he2021masked]]: MAE is a baseline in the linear and frozen-feature comparisons (Table 4, Table 10).
- related [[assran2023joint]]: I-JEPA is cited as a feature-space inpainting approach (Sec. 2, p. 3).
- related [[seitzer2023bridging]]: reconstructs patch features of a frozen DINO ViT for object-centric learning; DINOv2 is the successor encoder.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
