---
id: fan2024adaptive
title: "Adaptive Slot Attention: Object Discovery with Dynamic Slot Number"
authors: [Ke Fan, Zechen Bai, Tianjun Xiao, Tong He, Max Horn, Yanwei Fu, Francesco Locatello, Zheng Zhang]
year: 2024
venue: CVPR 2024 conference paper
url: https://arxiv.org/abs/2406.09196
arxiv: 2406.09196
doi:
pdf_sha256: cbc8b162a809c7011d826304118e4181f20885ce516666659d098c6f7b6b5fc7
tags: [object-discovery, slot-attention, slot-number, dynamic-slots, gumbel-softmax, dinosaur, unsupervised]
area: object-centric
area2:
status: read
read: 2026-11-28
---

# Adaptive Slot Attention: Object Discovery with Dynamic Slot Number

<!-- Version read: arXiv v1 (13 Jun 2024), whose PDF carries no venue; the CVPR 2024 venue (hence the id's year) comes from the brief and is not printed in the PDF. -->

## TL;DR

AdaSlot starts with K_max slots, keeps or drops each with a Gumbel-Softmax MLP, zeroes dropped slots'
masks in the mixture decoder, and penalises the expected slot count. On MOVi-C/E it matches or beats
the best fixed-K DINOSAUR (ARI 75.6 / 76.7) without the true count; on COCO it trails it slightly.

## Problem

Slot Attention needs the slot count K fixed in advance, which needs dataset knowledge and ignores
that object counts vary per image; too few slots under-segment and too many over-segment
(Sec. 1, Fig. 1, p. 1). GENESIS-V2 handles a variable count with a heuristic stopping rule
(Sec. 2, p. 2, App. I, p. 16).

## Method

- Backbone: slot attention on frozen DINO ViT-B/16 features, MLP mixture decoder, feature
  reconstruction as in DINOSAUR (pixel reconstruction and a CNN encoder on the toy set) (Sec. 3,
  Sec. 4, pp. 3-4; App. A-B, p. 11).
- Set K_max slots (an upper bound on objects per image). A two-layer MLP h_theta maps each slot to
  keep/drop logits; a straight-through Gumbel-Softmax gives a hard mask Z in {0,1}^K. The 2^K subset
  problem is factored mean-field into K independent binary choices (Sec. 3.1-3.2, Eq. 5-7, pp. 3-4).
- Masked slot decoder: dropped slots' alpha masks are zeroed before the softmax across slots
  ("zero mask": m~_i = Z_i m_i / (sum_l Z_l m_l + delta), Eq. 11, p. 4). Zeroing the slot vector or
  swapping in a learnable "dropped" embedding were tried and rejected (Sec. 3.3, Eq. 8-10, p. 4).
- Loss: reconstruction + lambda * expected number of kept slots (Eq. 3-4, p. 3). Without it the
  model keeps all slots (p. 3).
- Training: initialised from a fixed-K_max model trained 200k steps, then 500k steps with Adam lr
  4e-4, 10k warm-up, exponential decay, 8 T4 GPUs; K_max 24 (MOVi-E), 11 (MOVi-C), 33 (COCO);
  lambda 0.1 for MOVi-E/C and 0.5 for COCO (Sec. 4, p. 4, App. A, p. 11).

## Assumptions

- A1: K_max is at least about the largest object count in the data (the paper advises K_max near the dataset's maximum) (App. E, p. 14).
- A2: Frozen self-supervised DINO ViT-B/16 features are the reconstruction target and slot-attention input on MOVi and COCO (Sec. 4, p. 4).
- A3: Objects are large relative to the 16 px patch grid; dense small objects are a stated weak spot (App. K, p. 17).
- A4: Images contain up to about 10 (MOVi-C), 23 (MOVi-E), 10 (CLEVR10) objects; COCO images are mostly under 10 objects (Sec. 4, p. 4, Sec. 4.1, p. 6).
- A5: The mixture decoder (not the autoregressive Transformer decoder) is used, so slots compete for pixels (Sec. 3.3, p. 4).
- A6: Results are averaged over 3 seeds on still images; no video or temporal use (Sec. 4, p. 4).

## Claims

- C1: On MOVi-C (max 10 objects) AdaSlot reaches ARI 75.59, F1 84.25, mBO 35.64, CorLoc 76.80, beating DINOSAUR at every fixed K tried (3, 6, 9, 11) on ARI, F1, CorLoc and the information metrics; the best fixed-K ARI is 73.23 at K = 6 and GENESIS-V2 gets 39.65 at K = 6 [A1, A2, A4, A5, A6] (Sec. 4.1, Table 1, p. 5).
- C2: On MOVi-E (max 23 objects) AdaSlot gets ARI 76.73, F1 81.42, CorLoc 91.03 vs DINOSAUR's best ARI 76.01 (K = 9) and best mBO 30.54 (K = 24), i.e. comparable or better than the top fixed K; the 18-24-slot models keep precision at a higher level but AdaSlot has about 12 points more recall than the 18-slot model at the same precision [A1, A2, A4, A5, A6] (Sec. 4.1, Table 2, pp. 5-6).
- C3: Fixed-K DINOSAUR is sensitive to K: on MOVi-E ARI goes 36.78 (K = 3), 76.01 (9), 61.98 (24); on COCO 41.89 at K = 6 but 20.83 at K = 33 (just 6 to 8 slots costs about 4 ARI points); too many slots over-segment [A2, A5, A6] (Table 2-3, pp. 6-7, Sec. 4.1, p. 6).
- C4: On COCO (instance masks, K_max 33) AdaSlot has ARI 39.00 vs 20.83 for K = 33, and mBO 27.36 vs 24.09, but it does not beat the best fixed K (ARI 41.89 and mBO 27.77 at K = 6-7, F1 70.66 vs 68.37); the authors say COCO's incomplete annotations and clutter hurt [A2, A4, A5, A6] (Sec. 4.1, Table 3, pp. 6-7).
- C5: Stratified by ground-truth object count (Fig. 5), compared with two fixed-K DINOSAUR models (MOVi-C: 11 and 6 slots, MOVi-E: 13 and 24, p. 6), AdaSlot's ARI curve encompasses both and its mBO is comparable to the better-performing fixed model across the range; its recall matches the better fixed model for every count, and its precision lies between the two [A1, A2, A4, A5, A6] (Sec. 4.2, Fig. 5, pp. 6-7).
- C6: Predicted slot counts track the true object count: fixed-K models give a sharp peak at K, AdaSlot gives a roughly diagonal confusion heatmap (MOVi-C/E, CLEVR10, near-perfect on CLEVR10) but is imperfect at extreme counts; on MOVi-E it chose 13 and 6 slots for two images [A1, A2, A4, A5] (Sec. 4.2, Fig. 6, Fig. 8, p. 8, p. 12).
- C7: On CLEVR10 (pixel reconstruction) AdaSlot's ARI 97.65 and F1 98.21 are within about 0.5 of the best fixed K = 11 (98.06, 98.51), with lower mBO (22.51 vs 27.39) and CorLoc (37.00 vs 47.15), attributed to merging shadow regions into objects [A4, A6] (App. C, Table 5, p. 11, p. 13).
- C8: Compared with an oracle that gives DINOSAUR each image's true object count, AdaSlot matches or beats it: MOVi-C ARI 75.59 vs 75.68, MOVi-E 76.73 vs 74.97 [A1, A2, A4, A5, A6] (App. E, Table 10, p. 17).
- C9: Masked decoding design matters: zeroing the slot vector or using a learnable dropped slot collapses (ARI 0.00, one big group); the zero-mask variant gets ARI 75.30 vs 61.98 for 24 fixed slots; replacing the Gumbel hard mask with a soft one yields ARI 61.76 and always about K_max masks (MOVi-E, 200k steps) [A2, A5] (App. E, Table 6-7, Fig. 10-11, pp. 14-15).
- C10: The regulariser weight matters: on MOVi-E ARI is 62.99 at lambda 0.01, 75.30 at 0.1, 76.07 at 0.2, 33.52 at 0.5 and 0.01 at 1.0 (everything merged, recall 99.96) [A1, A2, A5] (App. E, Table 8, p. 16).
- C11: Robust to K_max: on MOVi-E (max 23 objects) ARI is 76.73 at K_max 24 and 70.64 at 40, still above fixed 24 slots (61.98); most metrics fall slowly as K_max grows, mBO rises (29.83 to 31.03) [A2, A4, A5] (App. E, Table 9, p. 17).
- C12: Downstream property prediction from kept slots only: on MOVi-C Jaccard 54.10 vs 51.43 for the best fixed K (6) (Table 4); on CLEVR10 Jaccard 87.25 vs 64.95 for the best fixed K (6) and R^2 0.76 vs 0.69 at K = 11 [A2, A4, A6] (Sec. 4.2, Table 4, p. 8, App. H, Table 13, p. 18).
- C13: Against MaskCut (CutLER's mask generator): AdaSlot has higher ARI on MOVi-E (77.48 vs 54.14), MOVi-C (72.81 vs 59.05) and COCO (40.38 vs 29.18), but lower mBO on MOVi-C and COCO [A2, A4, A6] (App. G, Table 12, p. 15, p. 18).
- C14: With a DINO ViT-B/16 backbone GENESIS-V2 gets ARI 68.48 / 72.99 / 24.30 on MOVi-C / MOVi-E / COCO at K = 6 (MOVi-C), 9 (MOVi-E) and 33 (COCO, the only K run), below AdaSlot's 75.59 / 76.73 / 39.00 [A2, A4, A6] (App. I, Table 14, p. 18).
- C15: Authors' stated limits: works best with clearly defined, thoroughly segmented objects; on dense small objects its performance "is not very outstanding" and it may produce fewer masks than a fixed-K model with K = K_max, missing small objects, although the fixed-K model over-segments [A3] (Sec. 4.2, p. 8, App. K, p. 17).

## Implementation notes

- Slot dim 128 (MOVi-E/C), 256 (COCO); 3 slot-attention iterations; slot-attention FFN hidden 4x slot dim (source: App. A, p. 11).
- Keep-probability MLP: two layers, hidden 4x slot dim, 2 outputs (source: App. A, p. 11).
- Decoder: 4-layer ReLU MLP outputting D_feat + 1 (alpha), hidden 1024 (MOVi) or 2048 (COCO) (source: App. A, p. 11).
- Gradient clipping 1.0, Adam betas (0.9, 0.999), lr decay half-life 100k steps (source: App. A, p. 11).
- CLEVR10: CNN encoder and broadcast decoder from Slot Attention, slot dim 64, hidden 128 (source: App. B, p. 11).
- delta in Eq. 11 is "a small positive value", unspecified (source: assumption, Eq. 11, p. 4).
- Code: project page kfan21.github.io/AdaSlot, listed as "will be available" and not read (source: abstract, p. 1).
- Ablations use 200k steps and one lambda sweep (source: App. A, E, p. 11, p. 14).

## Limitations / open questions

- Authors: struggles with COCO-like scenes with incomplete annotations and part-whole hierarchies; weak on dense small objects (App. K, p. 17, Sec. 4.2, p. 8).
- The count is limited by K_max and regularisation; lambda has a narrow good range (C10).
- Compute: only training hardware (8 T4) is stated; there is no per-image cost or throughput number. App. G (p. 15) says AdaSlot groups objects "in real-time", unquantified.
- Open question: with 16 px DINO patches, can 2-6 px sprites be seen at all? The paper offers no small-object benchmark.
- Open question: whether lambda or K_max needs retuning for 30-70+ objects; the largest count studied is 23 (MOVi-E).
- Image-only: it has no temporal consistency of the chosen slots.

## Related

- uses [[locatello2020slot]]: the slot attention bottleneck whose K it makes dynamic.
- uses [[seitzer2023bridging]]: the DINOSAUR feature-reconstruction setup and MLP mixture decoder, and the fixed-K baseline.
- related [[crawford2019spatially]]: box-based count latent (z_pres) approaches the paper cites as less flexible for varied scales and shapes (Sec. 2, p. 2).
- related [[lin2020space]]: spatial-attention family the paper contrasts with scene-mixture models (Sec. 2, p. 2).

## Experiments

<!-- kb:begin experiments -->
- [2026-11-29-object-encoder-x4b](../../experiments/2026-11-29-object-encoder-x4b/results.md): C6 inconclusive, C11 inconclusive, C15 inconclusive
<!-- kb:end experiments -->
