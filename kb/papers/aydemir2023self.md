---
id: aydemir2023self
title: Self-supervised Object-Centric Learning for Videos
authors: [Görkay Aydemir, Weidi Xie, Fatma Güney]
year: 2023
venue: NeurIPS 2023
url: https://arxiv.org/abs/2310.06907
arxiv: 2310.06907
doi:
pdf_sha256: 3a35c5750a7453a76ff48b0a72e3f17d0d9aa4715cc400ad97a43aa218f478a6
tags: [slot-attention, video, dinov2, slot-merging, token-drop, unsupervised-segmentation]
area: object-centric
area2: segmentation
status: read
read: 2026-11-29
---

# Self-supervised Object-Centric Learning for Videos

## TL;DR

SOLV: frozen DINOv2 features of a 5-frame clip (half the tokens dropped) go through slot attention,
a temporal slot transformer, slot merging and an MLP broadcast decoder reconstructing the middle
frame's features. FG-ARI 80.8 on MOVi-E (DINOSAUR 65.1), mIoU 45.32 on a YouTube-VIS 2019 subset.

## Problem

Slot-based object discovery works on synthetic video but needs extra cues (flow, depth, first-frame
masks) to scale to real video, and those cues degrade on real scenes (Sec. 1, p. 1-2). A fixed slot
count also over-segments scenes whose object count varies (Sec. 3.2.3, p. 5). The paper wants fully
unsupervised multi-object segmentation of real videos.

## Method

- Input: clip of 2n+1 frames (n=2), the middle frame is the target; output is a mask per discovered
  object, tracked across frames afterwards by Hungarian matching (Eq. 1, Sec. 3.1, p. 3).
- Token drop: patches are randomly dropped per frame before the encoder (Eq. 2, Sec. 3.2.1, p. 4);
  a frozen DINOv2 ViT-B/14 gives the features, last block, before final norm (Eq. 3, p. 4).
- Spatial binding: invariant slot attention (Biza et al.), per frame, with a shared learned
  initialisation across frames: slot vectors z, per-slot scale S_s and position S_p, and an
  absolute coordinate grid G_abs (dropped tokens masked) (Eq. 5-6, Sec. 3.2.2, pp. 4-5). Slots
  with the same index can bind the same object across frames.
- Temporal binding: a transformer encoder across the 2n+1 frames' slots with the same index
  (affinity only (2n+1)x(2n+1)), learnable temporal position code per frame (Eq. 7, p. 5).
- Slot merging: agglomerative clustering on slot cosine similarity, mean slot per cluster, so K_t
  <= K (Eq. 9, p. 5, Fig. 3, p. 6); part of training, not post-processing (p. 6).
- Decoder: DINOSAUR-style spatial broadcast MLP decoder producing features and alpha logits per slot,
  softmax over slots gives masks, output is the alpha-weighted sum (Eq. 10-11, p. 6). Loss: squared
  error between the DINOv2 features of the unmasked middle frame and the reconstruction (Eq. 12, p. 6).
- Training details are in App. B.3 (p. 15); invariant slot attention equations in App. C (pp. 15-16).

## Assumptions

- A1: Targets and inputs are frozen DINOv2 ViT-B/14 features; reconstruction is in feature space,
  not pixels (Sec. 3.2.1, p. 4, Eq. 12, p. 6).
- A2: Input is a short real-video clip (5 frames); the ablations are on a 300-video YouTube-VIS 2019
  train-split subset with 8 slots (Sec. 4.1, p. 6, App. B.1, p. 14).
- A3: Half of each frame's tokens are dropped in training (Fig. 7, p. 9, App. B.3, p. 15).
- A4: Training used 2xV100 GPUs, batch 48, about 300K iterations (App. B.3, p. 15).
- A5: On real video, scores are foreground-only mIoU and FG-ARI after Hungarian matching of predicted to
  ground-truth masks across the video (Sec. 4.1, p. 7).
- A6: Slots with the same index are assumed to bind the same region across consecutive frames,
  because they share one learned initialisation (Sec. 3.2.2, p. 5).
- A7: DAVIS17 results come from fine-tuning the YTVIS19-trained model (300 epochs, lr 1e-4, no slot
  merging) on DAVIS17 (App. B.3, p. 15).
- A8: MOVi-E results use the synthetic setting: 18 slots, 336x336 input (576 tokens), 60 epochs, and FG-ARI
  as a per-frame mean (Sec. 4.1, pp. 6-7, App. B.3, p. 15).

## Claims

- C1: On MOVi-E, SOLV reaches FG-ARI 80.8, against DINOSAUR 65.1, STEVE 54.1 and MoTok 52.4 without
  its motion-segmentation cue (66.7 with it), SAVi 39.2 (flow) and PPMP 63.1 (flow) [A1, A8]
  (Table 1, p. 7).
- C2: On the YouTube-VIS 2019 subset SOLV gets mIoU 45.32 / FG-ARI 29.11, against flow-supervised
  OCLR 32.49 / 15.88 and spectral clustering on DINOv2 features with the oracle object count
  28.17 / 16.19 [A1, A2, A5] (Table 2, p. 7).
- C3: On DAVIS17 (after fine-tuning) SOLV has mIoU 30.16, below OCLR's 34.60, but higher FG-ARI
  (32.15 vs 14.67); supervised VOS methods reach 66.4-67.0 mIoU [A1, A5, A7] (Table 2, p. 7,
  Table 7, p. 16).
- C4: Ablation, mIoU / FG-ARI: A (no merge, plain slot attention, no temporal) 37.75 / 27.05;
  B (merge only) 38.23 / 29.09; C (merge + temporal) 44.95 / 28.42; D (merge + invariant spatial
  binding) 44.94 / 27.38; E (all) 45.32 / 29.11. Merging alone gives little, temporal binding or
  invariant slot attention each give about +6.7 mIoU [A1, A2, A5] (Table 3, p. 8).
- C5: Without merging, more slots hurt (mIoU 43.29 / 39.90 / 36.04 at 6 / 8 / 12 slots); with merging
  mIoU is 44.90 / 45.32 / 43.19, i.e. merging beats no merging at every K (+1.6 / +5.4 / +7.2) but
  12 slots still score below 6 and 8. Best setting is 8 slots with merging [A1, A2, A5] (Table 4, p. 8, Sec. 4.4, p. 9).
- C6: Token drop trades memory for accuracy: ratios 0.30, 0.50, 0.75, 0.90 use about 29 down to 14 GB
  peak (memory and mIoU values read from the plot); mIoU rises as the ratio falls to 0.5, then
  falls slightly at 0.3, so dropping acts as a regulariser beyond saving memory. Ratio 0 was not run (memory) [A1, A2, A5] (Fig. 7, p. 9, Sec. 4.4, p. 9).
- C7: The frozen encoder's pretraining matters (token count fixed at 864): supervised ViT-B/16
  37.58 / 19.94, DINO ViT-B/8 39.53 / 24.70, DINO ViT-B/16 41.91 / 24.01, DINOv2 ViT-B/14
  45.32 / 29.11 (mIoU / FG-ARI) [A2, A5] (Table 5, p. 9).
- C8: Input resolution matters: 216, 384, 864 tokens give mIoU of roughly 39.5, 42.5, 45.3 (read from
  the plot) [A1, A2, A5] (Fig. 8, p. 16, App. D, p. 16).
- C9: The component ablation repeated on three disjoint 300-video subsets has the full model E best on
  both metrics (43.28 +- 2.57 mIoU / 31.33 +- 1.51), but E's lead over C (42.76 +- 2.09) and D
  (42.98 +- 2.01) is within one std, and unlike Table 3 B (37.20) falls below A (37.72) and C below D
  [A1, A2, A5] (Table 6, p. 16, App. D, p. 16).
- C10: A DINOSAUR-style baseline extended to video by matching mask indices across frames (model A)
  does poorly, and merging alone does not fix it, so the authors conclude over-clustering is not the
  main problem there [A1, A2, A5] (Sec. 4.4, p. 8, Table 3, p. 8).
- C11: Remaining failures: over-clustering despite merging, nearby same-class instances placed in one
  slot, small objects near large ones missed, and patch-level (not pixel-accurate) boundaries
  [A1, A2] (App. F, p. 17, Fig. 9, p. 17, Sec. 5, p. 10).
- C12: On DAVIS17 the best fine-tuned result is without slot merging, which the authors attribute to
  few objects per video [A1, A5, A7] (App. B.3, p. 15).
- C13: The authors present SOLV as the first fully unsupervised (no flow, depth or first-frame labels)
  multi-object segmentation method for real-world video, with state-of-the-art results on YTVIS19
  against the compared methods; a priority claim, only weakly testable [] (Abstract, p. 1, Sec. 5, p. 9).

## Implementation notes

- Slot dim D_slot = 128; DINOv2 features projected by a 2-layer MLP plus layer norm; GRU slot
  update with residual MLP (hidden 4 x D_slot); 3 binding iterations (App. B.2, p. 14, Eq. 17, p. 16)
  (source: App. B.2, p. 14).
- Initialisation: G_abs a coordinate grid in [-1, 1]; slots z Xavier; scale S_s and position S_p
  normal; S_s multiplied by delta = 5 so the relative grid has no large numbers (source: App. B.2, p. 14).
- Temporal transformer: 3 layers, 8 heads, hidden 4 x D_slot; unavailable frames (index < 0 or past
  the clip) masked; temporal positional embedding normal-initialised (source: App. B.2, p. 14).
- Merging: sklearn agglomerative clustering, complete linkage; merged slot is the cluster mean; the
  merged scale and position come from summed attention matrices, and the relative grid is projected
  by a linear layer and added to the broadcast slots before decoding. The "merge coefficient" 0.12 (stated for MOVi-E and YTVIS19, never defined) is
  guessed to be sklearn's distance_threshold on cosine distance (1 - similarity) with complete linkage,
  so slots merge when even the farthest pair has similarity above about 0.88 (source: assumption;
  value from App. B.3, p. 15).
- Merging is applied with a probability that grows logarithmically over epochs, to avoid merging
  immature slots; slots of consecutive frames are matched by Hungarian matching on slot similarity (source: App. B.3, p. 15).
- Decoder mapper: 5 linear layers with ReLU, hidden 1024, last layer outputs 768 + 1 (feature +
  alpha) (source: App. B.2, p. 15).
- MOVi-E: 18 slots, 336x336 (576 tokens), 60 epochs (~300K iterations), peak lr 4e-4, exponential
  decay, 5% linear warmup, merge coefficient 0.12. YTVIS19: 8 slots, 336x504 (864 tokens), 180
  epochs (~300K iterations), same lr. DAVIS17: fine-tune the YTVIS model, 300 epochs (~40K iterations),
  lr 1e-4 (source: App. B.3, p. 15).
- Adam, batch 48, gradient-norm clip 1, n=2, drop ratio 0.5, 2xV100 (source: App. B.3, p. 15).
- The default resolution is printed as 336x506 in App. D (p. 16) but 336x504 in App. B.3 (p. 15);
  504 matches the 864 tokens (source: App. B.3, p. 15).
- Videos' black borders removed; the 300 YTVIS evaluation videos' indices are promised with the
  code; no code link appears in the paper (source: App. B.1, p. 14).

## Limitations / open questions

- Slot merging is not differentiable, a simple fix for over-segmentation; a differentiable way to
  adapt to the object count is left to future work (Sec. 5, p. 10).
- Boundaries are patch-level; objects falling in one patch can share a slot (Sec. 5, p. 10).
- Evaluation is on a 300-video subset of YTVIS19's train split since no validation annotations exist
  (App. B.1, p. 14); DAVIS17 is only 30 videos (Sec. 4.1, p. 6).
- Open question: nothing in the paper analyses slots starting identical and staying so (symmetric
  initial state); the shared learned initialisation is described as promoting temporal binding.
- Open question: the paper doesn't report wall-clock time or per-iteration cost, so training length
  cannot be mapped to a time cap.
- Open question: all data is natural or MOVi video; nothing tests synthetic 2D game frames.

## Related

- uses [[locatello2020slot]]: spatial binding is slot attention, in its invariant-frame variant (Biza et al.).
- uses [[seitzer2023bridging]]: DINOSAUR's feature-space reconstruction and MLP broadcast decoder,
  and it is the strongest image baseline (65.1 FG-ARI on MOVi-E).
- uses [[oquab2024dinov2]]: the frozen DINOv2 ViT-B/14 is both the encoder and the reconstruction target.
- related [[zadaianchuk2023videosaur]]: concurrent video slot model on frozen DINO features (MOVi-E, YTVIS); not cited by SOLV.
- related [[kipf2022conditional]]: SAVi (flow-supervised video slots) is a baseline; SOLV needs no cues.
- related [[elsayed2022savi]]: SAVi++, a baseline reconstructing depth.
- related [[fan2024adaptive]]: also adapts the slot count, by a learned keep/drop gate instead of SOLV's merging by similarity.
- related [[delfosse2023continuity]]: motion-based supervision for slots, versus SOLV's none.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
