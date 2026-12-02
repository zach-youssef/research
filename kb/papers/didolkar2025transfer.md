---
id: didolkar2025transfer
title: On the Transfer of Object-Centric Representation Learning
authors: [Aniket Didolkar, Andrii Zadaianchuk, Anirudh Goyal, Mike C. Mozer, Yoshua Bengio, Georg Martius, Maximilian Seitzer]
year: 2025
venue: ICLR 2025 conference paper
url: https://proceedings.iclr.cc/paper_files/paper/2025/file/e9b0ae84d6879b30c78cb8537466a4e0-Paper-Conference.pdf
arxiv: 2408.09162
doi:
pdf_sha256: 79dc403385467ebc5a325fe793b392bbd57172872825091157d914f885c3b1c3
tags: [object-centric, slot-attention, dino, dinov2, fine-tuning, frozen-encoder, zero-shot, benchmark, object-discovery, image]
area: object-centric
area2:
status: read
read: 2026-11-28
---

# On the Transfer of Object-Centric Representation Learning

## TL;DR

FT-DINOSAUR trains the DINOv2 encoder of DINOSAUR against the features of a frozen copy (block-wise
decaying lr, top-k decoding, 518x518 stage): COCO FG-ARI 48.8 vs 40.5. COCO-trained models transfer
zero-shot across a 6-dataset benchmark (mean FG-ARI 71.3). Image-only: no video or tracking.

## Problem

Object-centric models are trained and tested on one dataset, and recent real-world ones keep the
pre-trained encoder frozen; DINOSAUR reported that unfreezing it collapses because the encoder's
features are also its targets (Sec. 1-2, pp. 1-3, Sec. 4.1, p. 7). The paper asks how well
existing models transfer zero-shot and whether encoder fine-tuning helps. (This note describes the
ICLR 2025 proceedings PDF, read in full. arXiv 2408.09162 v1, 17 Aug 2024, was titled "Zero-Shot
Object-Centric Representation Learning"; the v1 text was read first and the numbers here are
rechecked against the published version, which differs: for example a 6-dataset zero-shot
benchmark plus PASCAL VOC, and Scratch-DINOSAUR and learnable-slot variants.)

## Method

- Benchmark: 6 zero-shot evaluation sets (CLEVRTex, MOVi-C, MOVi-E, ScanNet, YCB, EntitySeg;
  18,874 images) trained on COCO; PASCAL VOC and COCO are added for analysis (8 sets in the
  fine-tuning study); metrics FG-ARI (main), mBO, on COCO panoptic ARI and class-agnostic PQ, and
  linear probes for position (R2) and category. Averages weight datasets by size. Slots at test
  time are set per dataset (Sec. 3.1, p. 4, Table E.9, p. 28, App. F, pp. 29-30).
- FT-DINOSAUR (Fig. 3, p. 6): DINOSAUR (slot attention on patch features, MLP decoder, feature
  reconstruction) with the encoder trainable and a second, frozen copy of the original encoder
  producing the targets (Sec. 4.1, p. 7).
- Stabilisers: block-wise exponentially decaying encoder learning rates, a lower encoder lr
  (0.5x), weight decay 0.01 on the encoder, cosine schedule, batch 128, base lr 3e-4, grad clip 0.1
  instead of 1.0 (Sec. 4.1, p. 7, App. C.4, pp. 25-26, Table C.8, p. 27).
- High-resolution adaptation: after 224x224 training, 10k more steps at 518x518 (37x37 = 1369
  patches) (Sec. 4.1, p. 7, Table C.8, p. 27).
- Top-k decoding: the MLP decoder combines only the k most active slots per patch, chosen by the
  slot-attention mask, so cost is O(N) for constant k instead of O(N C) for C slots; k=3 in the
  final model (Sec. 4.1, p. 7, App. C.3, p. 25, Eq. 6, Table C.8, p. 27).
- Training: 300k steps (ViT-S/14, 7 slots) plus 10k hi-res steps, one A100, 2-3 days per run
  (Table C.8, p. 27, App. D, p. 26).

## Assumptions

- A1: Evaluation and training are on single images; MOVi frames are treated as independent images (nine frames per video sampled for training) (Sec. 3.1, p. 4, App. E, p. 29).
- A2: The slot count is set per evaluation dataset (6, 7 or 11) following prior work, not inferred; the paper calls this a concession and leaves removing it to future work (App. E, p. 28, Table E.9, p. 28).
- A3: The target encoder is the original pre-trained encoder (DINOv2), kept fixed throughout training, except in the EMA and scratch variants (Sec. 4.1, p. 7, Table A.1, p. 16).
- A4: Ground-truth masks define the evaluation and are not used in training; a single labelling per image (instance masks, panoptic on COCO) is the reference (Sec. 3.1, p. 4, App. B, p. 23).
- A5: The fine-tuning ablations use DINOv2 ViT-S/14; the final comparison (Table 2) uses ViT-B/14 (Table 1, p. 8, Table 2, p. 9).
- A6: Scenes have at most about 23 objects (MOVi-E), 11 (MOVi-C), 3-10 (ClevrTex) or 2-6 (ScanNet, YCB); evaluation inputs are 224x224 crops for COCO, EntitySeg and VOC, 128x128 for MOVi, ScanNet and YCB, and 240x240 for ClevrTex (App. E, p. 29). How the 518x518 models (C9, C11, C13) are fed these datasets is not stated (reader's inference, App. E, p. 29).
- A7: The zero-shot claims use COCO as the single training set; "zero-shot" means unseen object categories, and the DINO/DINOv2 pre-training data is ignored (Sec. 3.1, p. 4, footnote 1, p. 4).

## Claims

- C1: Training DINOSAUR (DINO), SlotDiffusion and SPOT on COCO, zero-shot transfer to the benchmark datasets is decent: DINOSAUR and SlotDiffusion are on par in FG-ARI, SlotDiffusion is best in mBO (DINOSAUR has generally lower mBO than SPOT and SlotDiffusion), DINOSAUR is best on property probing on average, with category readout about as good as in-distribution (+1% rel.) and position R2 11% lower; SAM (comp., ViT-B, fixed mask count) is inferior to the unsupervised models on many datasets, with the exception of CLEVRTEX [A1, A2, A4, A6, A7] (Sec. 3.2, pp. 4-5, Fig. 1, p. 3, Fig. A.1, p. 16, Table A.7, p. 22).
- C2: Training DINOSAUR on natural data (COCO, EntitySeg, and even PASCAL VOC, which has few objects and less diversity) gives similar zero-shot performance and transfers to synthetic and hybrid data; the authors conclude complex natural data matters more than diversity. Training on synthetic or hybrid data transfers to such data but not to natural data; training and testing on matching data is best [A1, A2, A6] (Sec. 3.3, pp. 5-6, Fig. 2a, p. 5).
- C3: DINOSAUR trained on COCO subsets plateaus in-distribution at about 8,192 (2^13) samples and zero-shot at about 2^14 samples (the text prints "16 182"); no favourable data-scaling evidence was found up to 240k samples [A1, A2, A6] (Sec. 3.3, p. 6, Fig. 2b, p. 5).
- C4: Fine-tuning the encoder improves DINOSAUR's FG-ARI in-distribution on all 8 datasets (up to 11 points, ScanNet 52.8 -> 63.8) and mBO on most (up to 5, ScanNet 38.8 -> 43.8): e.g. MOVi-C 63.1 -> 71.9, MOVi-E 74.0 -> 82.0, COCO 42.4 -> 48.5, ClevrTex 91.3 -> 95.8 FG-ARI; mBO on YCB drops 28.9 -> 27.5 and is unchanged on ClevrTex (40.1), although the text says mBO improved on all 8 [A1, A2, A3, A5] (Sec. 5.1, pp. 8-9, Fig. 5, p. 9, Table A.4, p. 21).
- C5: On COCO (ViT-S/14, 3 seeds) the ablation FG-ARI/mBO/P-ARI/PQ goes: DINOSAUR ViT-B/16 40.3/27.2/37.1/14.4; DINOv2 swap 42.5/28.8/39.5/16.3; general hyperparameters without fine-tuning 42.9/29.1/39.8/16.8 (general hyperparameters alone give +0.4 FG-ARI over the swap, fine-tuning alone +4.0, fine-tuning with general hyperparameters +5.5; reader's differences); plus fine-tuning 46.5/29.8/42.2/17.9; plus general hyperparameters 48.0/30.6/42.8/18.8; plus encoder hyperparameters 48.5/30.7/42.6/19.0; plus top-k 46.4/32.0/43.5/19.5; plus hi-res 46.6/35.6/49.6/23.6 (5 seeds for the last two rows) [A1, A2, A3, A5] (Sec. 4.3, p. 8, Table 1, p. 8).
- C6: With the improved recipe the encoder can even be trained from random initialisation while predicting DINOv2 targets, without collapse (FG-ARI 42.3, mBO 27.3 on COCO), which the DINOSAUR paper reported as collapsing [A1, A2, A5] (Sec. 4.1, p. 7, App. A.2, p. 18, Table A.2, p. 18).
- C7: A student-teacher variant that updates the target encoder by EMA is worse than a fixed target: FG-ARI/mBO 0.09/13.6 at momentum 0, 23.6/16.4 at 0.999, 37.8/21.0 at 0.9999, 48.5/30.7 with a fixed target (momentum 1); the authors speculate fixed targets avoid gradual information loss [A1, A2, A5] (App. A.2, p. 16, Table A.1, p. 16).
- C8: Fine-tuning changes the encoder features: PCA components become more instance-centric, and per-image k-means on the fine-tuned features gives 34.0 FG-ARI / 28.7 mBO on COCO versus 27.4 / 24.7 for the original DINOv2 features [A1, A5] (Sec. 4.2, p. 8, Fig. 4, p. 7, Fig. A.4, p. 20, App. A.2, p. 18).
- C9: FT-DINOSAUR (ViT-B/14, top-k, hi-res) sets new COCO state of the art among unsupervised models: 48.8 FG-ARI, 36.3 mBO, 49.4 P-ARI, 23.9 PQ vs DINOSAUR 40.5/27.7/37.1/14.4, SlotDiffusion 37.3/31.4/47.6/21.0, SPOT 37.0/34.8/52.4/21.3 (SPOT is higher on P-ARI); it beats SAM (comp.) on all metrics and has higher FG-ARI than SAM (best) (44.9), whose mBO is 56.9 [A1, A2, A3, A5] (Sec. 5.2, p. 9, Table 2, p. 9, Table A.5, p. 21).
- C10: Zero-shot from COCO, the fine-tuned (no top-k, no hi-res, ViT-S/14) model is comparable or better than in-distribution fine-tuning on 5 of 7 datasets (Table A.4 caption); the text names ScanNet and EntitySeg as comparable, but on ScanNet only mBO is (42.8 vs 43.8) while FG-ARI is 8.4 lower (55.4 vs 63.8), and it is better on some (e.g. MOVi-C FG-ARI 76.4 vs 71.9, YCB mBO 44.4 vs 27.5); worse on MOVi-E (75.1 vs 82.0) and ClevrTex (87.5 vs 95.8) FG-ARI; fine-tuning did not overfit the data, which the authors read as adapting to the task [A1, A2, A3, A5, A6, A7] (Sec. 5.3, p. 9, Fig. 6, p. 10, Table A.4, p. 21).
- C11: Averaged over the six zero-shot datasets (weighted by dataset size), the full FT-DINOSAUR gets FG-ARI 71.2 (S/14) / 71.3 (B/14) and mBO 42.9 / 41.1, versus DINOSAUR 68.4/32.7, SlotDiffusion 65.8/41.2, SPOT 55.4/35.9, SAM (comp.) 55.2/45.7, SAM (best) 79.5/73.2; the Fig. 7 caption says FT-DINOSAUR is best in both FG-ARI and mBO, but Fig. 7 and Table 2 use the ViT-B/14 model (Table C.8 caption, p. 27; App. G, p. 30), whose mBO 41.1 is below SlotDiffusion's 41.2, so the best-in-both claim does not hold for mBO on the paper's reported model; it holds only for S/14 (42.9) and only against the object-centric baselines. SAM (comp.) is far ahead in mBO (45.7, 2.8 above S/14 and 4.6 above B/14). Table A.3 prints B/14's average as 71.5/40.8 against 71.3/41.1 in Table A.6 with the same per-dataset values (unexplained). Per dataset it does not always win: MOVi-E FG-ARI 71.1 (S) / 69.7 (B) vs DINOSAUR 71.1, ScanNet 54.8 / 55.8 vs DINOSAUR 57.4 [A1, A2, A5, A6, A7] (Sec. 5.3, pp. 9-10, Fig. 7, p. 10, Table A.6, p. 22, Table A.3, p. 19, Table C.8, p. 27, App. G, p. 30).
- C12: Top-k decoding lowers FG-ARI (-2.1 in the ablation) but lifts mBO (+1.3) and other metrics, and cuts decoder cost to O(N) for constant k [A1, A2, A5] (Sec. 4.3, p. 8, Table 1, p. 8, Sec. 4.1, p. 7).
- C13: High-resolution adaptation (518x518, 10k steps, applied on top of top-k) gives +3.6 mBO, +6.1 P-ARI, +4.1 PQ on COCO (FG-ARI +0.2), "without a high computational burden" (not measured) [A1, A2, A5] (Sec. 4.3, p. 8, Table 1, p. 8, Sec. 4.1, p. 7).
- C14: FT-DINOSAUR shows a slight upward OOD scaling trend with data (FG-ARI), too weak to claim it scales; DINOSAUR is better below about 5,000 samples [A1, A2, A5] (App. A.1, p. 16, Fig. A.3, p. 17).
- C15: Scratch-DINOSAUR (encoder from random init, DINOv2 targets, COCO only) transfers with FG-ARI mostly on par with DINOSAUR (printed benchmark average 67.1 vs DINOSAUR 68.4; FT-DINOSAUR S/14 71.2); the paper reports "a drop in mBO", which holds against FT-DINOSAUR and also against DINOSAUR: Scratch's mBO is below DINOSAUR's on 5 of 6 zero-shot datasets (MOVi-C 31.9 vs 34.5, MOVi-E 23.1 vs 24.2, ScanNet 36.9 vs 40.8, YCB 35.8 vs 42.2, ClevrTex 31.4 vs 35.2) and above only on EntitySeg (22.7 vs 19.4). Reader's computation: the printed Scratch average mBO 36.4 does not match its row, whose size-weighted average (Table E.9 sizes) is 66.2 FG-ARI / 30.0 mBO; the same method reproduces DINOSAUR's 68.4/32.7 and FT S/14's 71.1/42.9. Fully removing the pre-trained targets collapses on real-world data [A1, A2, A7] (App. A.2, p. 18, Table A.2, p. 18, Table E.9, p. 28).
- C16: Learnable slot initialisation instead of random gives COCO 44.3 FG-ARI / 29.9 mBO (vs 48.5 / 30.7), similar zero-shot FG-ARI on average (printed 68.2 vs 71.2) but much lower mBO (printed 31.3 vs 42.9); the configurations compared may differ, see Implementation notes; it also fixes the number of slots at training time, whereas random init lets the slot count change at test time [A1, A2, A5, A7] (App. A.2, p. 18, Table A.3, p. 19).

## Implementation notes

- Hyperparameter changes (batch 64 -> 128, base lr 4e-4 -> 3e-4, cosine instead of exponential decay, clip 1.0 -> 0.1; encoder lr x0.5, decay 0.85 per block, weight decay 0.01 with AdamW) came from a joint search, and not all are necessary (source: App. C.4, p. 26).
- Slot attention: 7 slots, 3 iterations, slot dim 256; MLP decoder 4 layers, hidden 2048 (source: Table C.8, p. 27).
- Hi-res stage: lr 1e-4, batch 64, 10k steps, warmup 333, top-k 3 (source: Table C.8, p. 27).
- Top-k decoding gathers the k top slots (by slot-attention mask) per patch, then decodes (source: App. C.3, p. 25, Eq. 6).
- COCO inputs are square centre crops at 224x224 with masks at 320x320; MOVi/ScanNet/YCB at 128x128, ClevrTex at 240x240 (source: App. E, p. 29).
- Code: project page rw-ocrl.github.io/ftdinosaur-paper (source: p. 1); no repository commit given.
- In Tables A.2 and A.3 the FT-DINOSAUR S/14 COCO column (48.5/30.7) equals the no-top-k, no-hi-res row of Table 1, and B/14's COCO column (46.9/29.5) does not match Table 2 (48.8/36.3), while the zero-shot columns equal Table A.6 (full model, e.g. MOVi-C mBO 44.2 against 34.9 in the no-hi-res row of Table A.4). So the COCO comparisons in C15 and C16 may mix configurations (reader's inference). The learnable-init average recomputes (size-weighted) to 69.0/30.3 against the printed 68.2/31.3; the conclusion is unchanged (source: Tables A.2-A.4, pp. 18-21, Table 1, p. 8).
- Table A.5 lists FT-DINOSAUR ViT-S/14 as 46.6/35.6/49.7/23.5 whereas Table 1 shows 46.6/35.6/49.6/23.6 (source: Table A.5, p. 21, Table 1, p. 8; the difference is unexplained; A.5 averages 5 seeds for S/14). The text of Sec. 5.3 gives the mBO gap to SAM (best) as 30.7, while Table A.6 gives 73.2 - 42.9 = 30.3 (S/14) (source: p. 10, p. 22; unexplained).

## Limitations / open questions

- Benchmark covers only natural and synthetic images, not medical or satellite; masks and linear probes only, no richer downstream tasks (Sec. 6, p. 10).
- Failure modes: over-grouping and over-splitting from a wrong slot count, tiny objects merged into the background, odd 3D scenes (App. B, pp. 19, 23, Fig. B.5, p. 24). The paper says low resolution "inhibits capturing smaller objects" (Sec. 4.1, p. 7), and that SAM's mBO lead comes partly from finding more small objects (Sec. 5.2, p. 9).
- Fixed number of slots; ground truth gives one labelling per image although part-whole hierarchies are legitimate (App. B, p. 23, Sec. 3.1, p. 4).
- Only image-level evaluation; no temporal tracking or slot consistency (Sec. 3.1, p. 4; the paper cites video methods only in related work).
- Open question (reader's): the frozen target copy needs a second encoder forward pass; the paper doesn't measure its cost, only that a run takes 2-3 days on one A100 (App. D, p. 26).
- Open question (reader's): tiny objects are named as a failure case; does the 518x518 stage help sprites of a few pixels? Not tested.
- Open question (reader's): how the 518x518-trained models are evaluated on the 128x128 and 240x240 datasets is not stated (App. E, p. 29).

## Related

- extends [[seitzer2023bridging]]: DINOSAUR with a trainable encoder, a frozen target copy, top-k decoding and hi-res adaptation.
- uses [[locatello2020slot]]: Slot Attention as the grouping module.
- related [[zadaianchuk2023videosaur]]: same group; video-level counterpart with frozen features (its temporal-similarity loss is not used here).

## Experiments

<!-- kb:begin experiments -->
- [2026-11-30-object-encoder-x4c](../../experiments/2026-11-30-object-encoder-x4c/results.md): C16 inconclusive
- [2026-12-01-object-encoder-x4c-stage2](../../experiments/2026-12-01-object-encoder-x4c-stage2/plan.md) (approved): tests C16
<!-- kb:end experiments -->
