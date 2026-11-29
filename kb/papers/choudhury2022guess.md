---
id: choudhury2022guess
title: "Guess What Moves: Unsupervised Video and Image Segmentation by Anticipating Motion"
authors: [Subhabrata Choudhury, Laurynas Karazija, Iro Laina, Andrea Vedaldi, Christian Rupprecht]
year: 2022
venue: BMVC 2022 (arXiv v2 read)
url: https://arxiv.org/abs/2205.07844
arxiv: 2205.07844
doi:
pdf_sha256: 1cb8ef402aefcbe56bdc0bf394128ad82f04f1efe43d6ddf0b4c88a7145ca21f
tags: [motion-segmentation, optical-flow, common-fate, self-supervised, video-object-segmentation, unsupervised-image-segmentation, unsupervised-object-discovery]
area: segmentation
area2: object-centric
status: read
read: 2026-11-28
---

# Guess What Moves: Unsupervised Video and Image Segmentation by Anticipating Motion

## TL;DR

Trains an image segmenter that sees one RGB frame to predict K regions whose optical flow is fitted
by per-region quadratic models in closed form; K = 4 regions merge to 2 via DINO spectral clustering.
Reaches DAVIS 79.5 / STv2 78.3 / FBMS 77.4 J, no labels, trained on the evaluation videos.

## Problem

Motion-only methods are blind to stationary objects, and appearance-only methods lack an object
cue; the paper wants motion to supervise an appearance-based segmenter so that, at test time,
objects are found even when not moving, and the same network works on still images (Abstract,
Sec. 1, pp. 1-2).

## Method

- Network Phi maps an RGB frame to K soft masks (Eq. 1, Sec. 3.1, p. 5). Optical flow F for the
  frame comes from a frozen off-the-shelf estimator (RAFT) and serves only as supervision (Fig. 1,
  p. 4, Sec. 4.1, p. 8).
- Each region k gets a parametric flow model, fitted by weighted least squares and not predicted:
  constant, affine, or a 12-parameter quadratic model F_u ~ A_k u + b_k with u = [x, x^2, y, y^2,
  xy] (Sec. 3.1, p. 5). Loss is the mask-weighted squared residual summed over pixels and regions
  (Eq. 2-3, p. 5); the model parameters are minimised out per region, in closed form (Eq. 4, p. 5,
  App. B, pp. 19-20). Training averages the loss over (frame, flow) pairs (Eq. 5, p. 6).
- Over-segmentation: K > 2 regions (K = 4 default), because the quadratic model can't fit
  parallax and non-rigid motion; regions are then merged to foreground and background by spectral
  clustering with 2 components on an affinity of mean DINO-ViT features per region (Eq. 6,
  Sec. 3.2, p. 6).
- Two modes (Sec. 3.3, p. 6): internal learning on the same unlabeled videos (video object
  segmentation), and transductive learning, training on videos then segmenting unseen still images.
- Static objects: the network sees only an RGB frame, so it can segment objects that are not moving
  at test time; flow is not needed at inference (Sec. 1, p. 2, Sec. 3.3, p. 6).
- Architecture: MaskFormer segmentation head on a DINO-pretrained ViT (self-supervised; named "ViT-B" in
  Sec. 4.1, p. 8 but "ViT-8" in App. A, p. 19 and Table 5, p. 21; the patch size is not stated in the
  pages read, so unknown); a plain U-Net is the alternative (Sec. 4.1, p. 8, App. A, p. 19).

## Assumptions

- A1: Pixels of one object share a coherent flow pattern that a low-order parametric model (affine or quadratic) can approximate region by region (Sec. 3.1, p. 5).
- A2: Optical flow comes from a frozen pretrained estimator (RAFT, PWC-Net or ARFlow), whose quality affects the result (Sec. 4.1, p. 8, App. C.2, p. 23).
- A3: The output is a foreground-background split (final K = 2 after merging); several foreground objects are not separated (Sec. 3.2, p. 6, Sec. 5, p. 10).
- A4: The training videos contain objects that move at least sometimes, relative to the background (reader's inference, Sec. 3.3, p. 6).
- A5: Merging relies on features from a self-supervised ViT (DINO) pretrained on ImageNet images (Sec. 4.1, p. 8, App. A, p. 19).

## Claims

- C1: Video segmentation by internal learning (the network is trained without labels on the same videos it is evaluated on, Sec. 3.3, p. 6, App. C.1, p. 21), J without CRF: DAVIS 79.5, STv2 78.3, FBMS 77.4 with MaskFormer; 78.3 / 76.8 / 72.0 with a U-Net trained from scratch; with CRF 80.7 / 78.9 / 78.4, with RAFT flow, a single input RGB frame and no annotations [A1, A2, A3, A5] (Table 1, p. 7, Sec. 4.2, p. 8).
- C2: Training takes 15k iterations at batch size 8 with 128x224 RGB input; the runtime column of Table 1 lists 0.027 s (U-Net) and 0.059 s (MaskFormer) per frame, and the table doesn't say whether flow computation is included, while DS (the supervised-pretrained prior method) needs 1800 s per sequence [A2] (Table 1, p. 7, App. A, p. 19).
- C3: A richer motion model is better on DAVIS (K = 4): constant 76.8, affine 77.1, quadratic 79.5 J [A1] (Table 2, p. 9, Sec. 4.3, p. 9).
- C4: Over-segmentation helps up to K = 4 on DAVIS (quadratic model, J / oracle-merge J): K = 2 74.5 / 74.5, K = 3 77.8 / 79.5, K = 4 79.5 / 81.5, K = 5 76.0 / 79.9; at K = 5 the merging step is harder, and for K <= 4 spectral clustering nearly reaches the oracle [A1, A3, A5] (Table 2, p. 9, Sec. 4.3, p. 9).
- C5: Clustering DINO features without motion is far worse: spectral clustering K = 2 gets 15.79 / 14.89 / 27.45 (DAVIS / STv2 / FBMS), K-means K = 2 20.24 / 21.14 / 38.25, K-means with K = 4 and merging 41.79 / 34.84 / 48.80, against 79.5 / 78.3 / 77.4 with motion [A5] (Table 6, p. 22).
- C6: The flow estimator matters: DAVIS J is 66.9 with ARFlow (unsupervised), 74.9 with PWC-Net and 79.5 with RAFT (both supervised flow); with ARFlow it beats the other fully unsupervised methods MG (53.2) and AMD (57.8) [A2] (Table 7, Table 8, p. 22, App. C.2, p. 23).
- C7: Pretraining matters little on DAVIS but helps on the smaller datasets (the paper's Table 5 caption says the method benefits from pretraining; the from-scratch Swin-tiny trains 20k iterations instead of 15k; the U-Net, always from scratch, keeps 15k): ViT DINO 79.5 / 78.3 / 77.4, U-Net without pretraining 78.3 / 76.8 / 72.0, Swin-tiny with self-supervised MoBY 78.3 / 77.4 / 74.6, with supervised classification 78.9 / 77.7 / 75.5, Swin-tiny without pretraining 78.3 / 75.2 / 68.8, ResNet-50 supervised 77.5 / 75.8 / 72.9; the best results come with DINO features, and FBMS drops from 77.4 to 68.8 (Swin-tiny) and 72.0 (U-Net) without pretraining [A5] (Table 5, p. 21, App. C.2, p. 22).
- C8: On unseen videos (trained on the training set, no motion at test time), J on DAVIS / FBMS is 62.5 / 65.4 with ARFlow and 66.8 / 73.2 with RAFT; 20 test-time adaptation steps with the training loss on the evaluation sequence (no labels) raise these to 65.2 / 67.6 (ARFlow) and 76.3 / 77.1 (RAFT), against AMD with 100 steps at 57.8 / 47.5 and EM at 69.3 / 57.8 [A2] (Table 4, p. 21, App. C.1, p. 21).
- C9: Trained on DAVIS, FBMS and STv2 jointly with no fine-tuning, the model segments still images: CUB J 64.6, DUTS 49.2, ECSSD 56.1, DUT-OMRON 41.31 (accuracy 93.5, 91.5, 88.5, 89.3); on J every listed prior method that reports a J score is higher on all four benchmarks (e.g. CUB 66.4-76.9, ECSSD 68.4-78.1), including [55, 56, 85], which also avoid dataset-specific training (p. 10); GWM has the best F-beta on CUB (80.9) and DUTS (65.6); failure cases are ambiguous foregrounds (many prominent objects, few annotated), poor boundaries, and close-ups of stationary objects such as signs (ECSSD) and buildings (DUT-OMRON) [A3, A5] (Table 3, p. 9, App. D, p. 24, Fig. 8, p. 30).
- C10: Failure cases in video: confusion by ripples and reflections in water, the front wheel rotating in a different direction, and challenging scenes with small details or non-connected instances [A1, A3] (Fig. 2, p. 8, Sec. 4.2, p. 8).
- C11: Egomotion: sequences with strong camera motion (libby in DAVIS, camel01 in FBMS) are segmented well; when only the camera moves the flow would still highlight objects through parallax, but the learning signal is probably weaker for far objects, and fine-tuning on scenes with egomotion where only small or far objects are present might teach the model to ignore them [A1, A2] (App. D, p. 23).

## Implementation notes

- RAFT flow on all DAVIS, STv2 and FBMS frames at original resolution; frame gaps {-2, -1, 1, 2} (DAVIS, STv2) and {-6, -3, 3, 6} (FBMS); one gap sampled at random per iteration (source: App. A, p. 19).
- RGB input is bicubically resized to 128x224; flow is nearest-neighbour resized to 480x854 for the loss; logits are bilinearly upsampled for the loss and for evaluation (source: App. A, p. 19).
- AdamW, lr 1.5e-4 after a 1.5k-iteration linear warm-up from 1e-6, polynomial decay, batch 8, 15k iterations, gradient clipping at norm 0.01, loss multiplier 0.03; U-Net: batch 16, lr 7e-4, clip at 5.0 (source: App. A, p. 19).
- MaskFormer's PixelDecoder is extended with [Conv(3), UpsampleNN(2), Conv(1)] x 2 to give full-resolution masks, since it predicts at 1/4 resolution; backbone features from layers 6, 8, 10, 12 (source: App. A, p. 19).
- Closed-form fit per region: A* = Sigma_FO Sigma_OO^-1, b* = mu_F - A* mu_O, with mask weights normalised to sum to 1 (source: App. B, pp. 19-20).
- Flow cost: the paper reports no cost for the flow network itself; DS's training is quoted as 30 min per sequence (Table 1, p. 7) (source: Table 1, p. 7).
- Merge details beyond Eq. 6 (eigen-solver, how often the clustering runs) are not stated (source: assumption, standard spectral clustering).

## Limitations / open questions

- Several objects are not separated; the authors list "separate multiple objects" and 3D shape-aware motion models as future work (Sec. 5, p. 10).
- Struggles with small details and non-connected objects, and with ambiguous foregrounds in still images and with close-ups of stationary objects (Sec. 4.2, p. 8, App. D, p. 24).
- Open question: motion models are chosen for camera-scale scenes; whether a 12-parameter quadratic region model fits small sprites with 2-6 px extent and a scrolling background is untested.
- Open question: the abstract calls the method robust to the flow backbone, but C6 shows 66.9 (ARFlow) vs 79.5 (RAFT); the note follows the data.
- Open question: with K = 4 needing a DINO merge, the paper doesn't report how often the merge picks wrong; only that spectral clustering is near the oracle for K <= 4 (Table 2, p. 9).
- Open question: how the method behaves on a purely static background with a few moving objects (no parallax) is not tested separately.

## Related

- related [[yang2021grouping]]: the paper's MG baseline; it feeds flow to the network, this paper feeds RGB and uses flow only as a loss (Sec. 2, p. 3, Table 1, p. 7).
- related [[locatello2020slot]]: slot-based object discovery is contrasted with the reconstruction bottleneck used here (Sec. 2, p. 4).
- related [[seitzer2023bridging]]: object-centric learning with DINO features on real data.
- related [[delfosse2023continuity]]: motion as a training signal for object representation.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
