---
id: cheng2022masked
title: Masked-attention Mask Transformer for Universal Image Segmentation
authors: [Bowen Cheng, Ishan Misra, Alexander G. Schwing, Alexander Kirillov, Rohit Girdhar]
year: 2022
venue: CVPR 2022
url: https://arxiv.org/abs/2112.01527
arxiv: 2112.01527
doi:
pdf_sha256: a360185a7682efb920247c916c448555a5262e3c52e0710192626592ea267d6f
tags: [segmentation, mask-classification, set-prediction, transformer, object-queries, hungarian-matching, detr]
area: segmentation
area2:
status: read
read: 2026-11-28
---

# Masked-attention Mask Transformer for Universal Image Segmentation

## TL;DR

DETR-style mask classification whose decoder cross-attention is restricted to each query's previous
mask. One architecture, trained per task, gets 57.8 PQ (COCO panoptic), 50.1 AP (instance), 57.7
mIoU (ADE20K) with Swin-L; R50 beats MaskFormer's 300-epoch result in 50 epochs.

## Problem

Segmentation tasks (panoptic, instance, semantic) each had specialised architectures. Universal
mask-classification architectures (MaskFormer, K-Net) lagged the specialised ones, by over 9 AP on
instance segmentation, and trained slowly (MaskFormer: 300 epochs for 40.1 AP on COCO instance,
one image per 32 GB GPU) (Sec. 1, pp. 1-2).

## Method

- Meta architecture of MaskFormer: backbone, pixel decoder producing per-pixel embeddings, and a
  Transformer decoder over N object queries (C-dim vectors) trained with a set-prediction loss;
  each query gives a class and a binary mask (dot product of the query with the pixel embeddings)
  (Sec. 3.1, p. 3, Fig. 2).
- Masked attention: attention logits get a mask M_{l-1} that is 0 where the previous decoder
  layer's mask prediction (resized, binarised at 0.5) is foreground and -inf elsewhere
  (Eq. 2-3, Sec. 3.2.1, p. 4). Hypothesis: local features suffice to update queries and context
  comes from self-attention.
- High-resolution features: the pixel decoder's 1/32, 1/16, 1/8 maps feed successive decoder
  layers round-robin, each with sinusoidal position plus a learnable scale-level embedding; L=3
  repeats gives 9 layers (Sec. 3.2.2, p. 4).
- Optimisation changes: the decoder layer order is switched to masked attention first, then
  self-attention; learnable query features (X0) that are supervised directly (they predict masks
  M0 before the decoder); dropout removed (Sec. 3.2.3, p. 4). Auxiliary loss on every
  intermediate decoder layer and on the learnable queries (Sec. 4.1, p. 5).
- Point-sampled losses: for matching, the same K uniformly sampled points for all predictions and
  ground truths; for the final loss, different importance-sampled K points per pair; K = 12544
  (112x112) (Sec. 3.3, p. 4).
- Loss: L_mask = 5.0 BCE + 5.0 dice; total L_mask + L_cls with lambda_cls 2.0 for matched
  predictions and 0.1 for "no object" (Sec. 4.1, p. 5). Pixel decoder MSDeformAttn (6 layers on
  1/8, 1/16, 1/32 plus an upsampling layer for 1/4); 100 queries by default (Sec. 4.1, p. 5);
  200 for Swin-L COCO panoptic/instance (Tables 1-2, pp. 5-6, App. B, p. 11).
- Training: AdamW, lr 1e-4, weight decay 0.05, backbone lr multiplier 0.1, lr decayed 10x at
  0.9 and 0.95 of training, batch 16, 50 epochs, large-scale jitter (scale 0.1-2.0, 1024x1024
  crop) (Sec. 4.2, p. 5). Semantic segmentation: multiplier 0.1 on both CNN and Transformer
  backbones (Sec. 4.2, pp. 5-6).
- Inference: instance confidence = class confidence x mean foreground mask probability (Sec. 4.1,
  p. 5).

## Assumptions

- A1: Natural photographs with annotated objects/regions at roughly 512-1024 px resolution; COCO,
  ADE20K, Cityscapes, Mapillary (Sec. 4, pp. 4-5).
- A2: The backbone is initialised from ImageNet pretraining (ImageNet-22K for the headline Swin-L
  results) (Sec. 4.2, p. 5, Table 1, p. 5).
- A3: Mask losses and matching use a mask-supervised set of ground-truth segments per image
  (panoptic masks for things and stuff) (Sec. 4, pp. 4-5).
- A4: Results are with 100 or 200 queries; images contain at most on the order of tens of
  segments (reader's inference, Table Xa, p. 17).

## Claims

- C1: Mask2Former sets state of the art with one architecture: 57.8 PQ on COCO panoptic val
  (Swin-L, 200 queries, 100 epochs), 50.1 AP on COCO instance val, 57.7 mIoU on ADE20K val with
  multi-scale inference [A1, A2, A3] (p. 1, Table 1, p. 5, Table 2, p. 6, Table 3, p. 6).
- C2: It converges far faster than MaskFormer: R50 reaches 51.9 PQ in 50 epochs against
  MaskFormer's 46.5 PQ in 300; 25 epochs reach most of the quality with standard augmentation
  and 50 almost converge with large-scale jitter [A1, A2, A3] (Table 1, p. 5, Fig. IV, p. 17,
  App. C.1, p. 13).
- C3: Removing masked attention costs the most in the R50 ablation (AP 43.7 to 37.8, PQ 51.9 to
  47.1, mIoU 47.2 to 45.5); removing high-resolution features costs 2.2 AP, 1.7 PQ [A1, A2, A3]
  (Table 4a, p. 7).
- C4: Masked attention beats plain cross-attention, SMCA-style spatial modulation and mask
  pooling on all three tasks (43.7 AP vs 37.8 / 37.9 / 43.1) [A1, A2, A3] (Table 4c, p. 7).
- C5: Cross-attention puts about 20% of its weight on the matched foreground, masked attention
  about 59%; with masked attention a single decoder layer already outperforms 9 layers of
  cross-attention in PQ [A1, A2, A3] (Fig. I, Fig. II, App. C.2, pp. 13-14).
- C6: The optimisation changes (learnable query features, attention order, no dropout) together
  add about 1.4 AP, 1.1 PQ, 0.9 mIoU at no extra compute; the learnable-query part contributes
  0.8 AP [A1, A2, A3] (Table 4b, p. 7).
- C7: Learnable query features help only when supervised before the decoder (43.7 AP with, 42.9
  without, 42.9 for DETR-style zero init); the supervised learnable queries act as region
  proposals with AR@100 of 50.3 on COCO val, against 56.8 at decoder layer 3 and 57.7 at layer 9
  [A1, A2, A3] (Table Xb, p. 17, Fig. 3, p. 8).
- C8: Computing the matching and final losses on K = 12544 sampled points cuts training memory
  from 18 GB to 6 GB per image without hurting AP/PQ/mIoU, and matching on points even adds
  (43.7 vs 43.1 AP, 51.9 vs 51.4 PQ) [A1, A2, A3] (Table 5, p. 7, Sec. 3.3, p. 4).
- C9: The best number of queries depends on segments per image: for instance and semantic tasks
  100 queries is best (43.7 AP, 47.2 mIoU; 50 queries 42.4 AP; 200 give 43.5; 300 43.5; 1000
  drops to 40.3 AP and 44.8 mIoU), while panoptic keeps improving to 200 queries (51.9 PQ at 100,
  52.2 at 200; 50 queries give 50.5) [A1, A2, A3, A4] (Table Xa, p. 17, App. C.3, p. 15).
- C10: The new training recipe alone lifts MaskFormer (34.0 to 37.8 AP, 46.5 to 48.2 PQ, 44.5 to
  45.3 mIoU) and the new decoder adds a further 3.7 AP, 2.5 PQ, 0.3 mIoU with the same FPN
  and recipe [A1, A2, A3] (Table XIc, Table XId, p. 17).
- C11: The pixel decoder matters per task: BiFPN is the best alternative on instance (43.5 AP),
  FaPN on semantic (46.8 mIoU), and MSDeformAttn is best on all three, narrowly on PQ (43.7 AP,
  51.9 PQ, 47.2 mIoU; BiFPN and FaPN tie at 51.8 PQ; plain FPN 41.5 / 50.7 / 45.6) [A1, A2, A3]
  (Table 4e, p. 7).
- C12: Weak spots stated by the authors: small objects (R50 gains +7.0 AP^S but +10.6 AP^L over
  MaskFormer, and Swin-L's 29.9 AP^S trails QueryInst's 30.8 and HTC++'s 31.0), and a panoptic-only
  trained model is slightly worse on instance and semantic than task-specific training (e.g. COCO
  instance AP 41.7 vs 43.7, ADE20K mIoU 46.1 vs 47.2) [A1, A2, A3] (Sec. 4.3, p. 6, Sec. 4.6, p. 8, Table 7, p. 8).
- C13: Mask2Former has a better compute-performance trade-off than MaskFormer: its lightest Swin
  instantiation beats MaskFormer's heaviest with about a quarter of the FLOPs [A1, A2, A3]
  (Fig. III, p. 16, App. C.4, p. 16).

## Implementation notes

- Matching cost: the paper says the matching loss is computed on K sampled points and defers to
  MaskFormer for the rest; the cost terms and weights are not stated (source: assumption, a
  guess: the same class + BCE + dice terms and weights as the loss).
- Query count 100 default, 200 for Swin-L panoptic/instance on COCO, ADE20K, Cityscapes and
  Mapillary panoptic (source: Sec. 4.1, p. 5; App. B.1-B.2, pp. 11-12).
- Cityscapes: crop 512x1024, batch 16, 90k iterations; ADE20K crops 512 or 640; Mapillary 300k
  iterations, poly schedule, longer side 2048 (source: App. B, pp. 11-13).
- Learning rate 1e-4, weight decay 0.05, backbone multiplier 0.1 (source: Sec. 4.2, p. 5).
- Mask threshold 0.5 for the attention mask; at layer 0 the mask comes from the learnable
  queries (source: Eq. 3, p. 4).
- FLOPs and fps measured on 100 val images, V100, batch 1 (source: Sec. 4.2, p. 5).
- Project page bowenc0221.github.io/mask2former; the training settings follow Detectron2's
  large-scale-jitter Mask R-CNN baselines (source: p. 1, Sec. 4.2, p. 5).

## Limitations / open questions

- Needs separate training per task; the single "train once for all tasks" goal is not met
  (Sec. 4.6, p. 8, Table 7).
- Small objects and use of the multi-scale feature pyramid are called out as the next problem
  (Sec. 4.6, p. 8).
- Reader's questions: all numbers are on natural photos with at most tens of instances; at
  256 queries on a small image with many tiny objects the query ablation (1000 queries hurt
  instance AP) suggests the count must be tuned. Bipartite matching and point sampling are
  untested on tiny (2-pixel) objects, where uniform point sampling would rarely hit a
  foreground pixel (reader's inference; importance sampling in the final loss is the paper's
  mitigation, Sec. 3.3, p. 4).
- No experiment with frozen backbones or fine-tuning schedules beyond the 0.1 backbone
  multiplier.

## Related

- related [[kipf2022conditional]]: its C11 Hungarian-matching-vs-conditioning result concerns matching-based targets, which are the Mask2Former-style alternative to conditioning slots on prompts.
- related [[locatello2020slot]]: slot-based alternative to queries for grouping.
- related [[he2021masked]]: masked-autoencoder pretraining of backbones as in the patch-token path.

## Experiments

<!-- kb:begin experiments -->
- [2026-11-28-object-encoder](../../experiments/2026-11-28-object-encoder/results.md): C12 inconclusive
- [2026-11-29-object-encoder-x4b](../../experiments/2026-11-29-object-encoder-x4b/plan.md) (proposed): tests C12
<!-- kb:end experiments -->
