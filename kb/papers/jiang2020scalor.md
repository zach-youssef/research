---
id: jiang2020scalor
title: "SCALOR: Generative World Models with Scalable Object Representations"
authors: [Jindong Jiang, Sepehr Janghorbani, Gerard de Melo, Sungjin Ahn]
year: 2020
venue: ICLR 2020 conference paper
url: https://arxiv.org/abs/1910.02384
arxiv: 1910.02384
doi:
pdf_sha256: 013f443168872151a20226dfbc5c94b174b48da4288b4487a34ba3cc3971be8a
tags: [object-discovery, tracking, world-model, grid-cells, proposal-rejection, video, many-objects, unsupervised]
area: object-centric
area2: world-models
status: read
read: 2026-11-28
---

# SCALOR: Generative World Models with Scalable Object Representations

<!-- Version read: arXiv v4 (4 Mar 2020). The note's year follows the venue (ICLR 2020), which the PDF itself doesn't print. -->

## TL;DR

SCALOR is a SQAIR-style video model with parallel discovery (one proposal per grid cell, then
rejection of overlaps with tracked objects) and per-object tracker RNNs, plus a background module.
It tracks 90-110 moving objects (MOTA 84.6%) at flat per-frame latency; SQAIR fails past about 8.

## Problem

SQAIR discovers and propagates objects sequentially with RNNs, so cost per frame is O(|O_t|) and
discovery fails beyond a few objects (citing Crawford and Pineau); it also has no background
model, so it only handles scenes without background (Sec. 1-2, pp. 1-3). SCALOR targets crowded
scenes with dynamic backgrounds (Sec. 1, p. 2).

## Method

- Image x_t is generated from a background latent and a set of object latents (z_pres, z_where =
  (pos, scale, depth), z_what), with depth to order occlusion; the object set is propagated objects
  plus newly discovered ones (Sec. 3.1, Eq. 3, p. 3).
- Propagation: each existing object has its own tracker RNN h_{t,n}; z_pres for the next step is a
  Bernoulli from an MLP of h; objects with z_pres = 0 are deleted with their RNN. All trackers
  update in parallel, with no conditioning on other objects (Sec. 3.1, Eq. 4, p. 3).
  In inference each tracker attends to a crop of the feature map (half the map's width and height)
  centred on the object's previous position, so it needs no long-range search (Sec. 3.2, p. 4).
- Discovery by proposal-rejection: the image is covered by an H x W grid of cells; each cell
  proposes one object latent in parallel (from a ConvLSTM feature map); a proposal is rejected when
  the fraction of its mask overlapping the propagated objects' mask exceeds a threshold tau
  (Sec. 3.1, Eq. 5-6, p. 3, Alg. 1, p. 13).
- Propagation collapse: a high-capacity parallel discovery module explains everything and
  nothing is propagated (objects are rediscovered each step). Two fixes: bias the initial
  propagation probability high, and apply the same rejection step at inference (Sec. 3.2, Eq. 8,
  p. 5).
- Background: a continuous latent per frame from a background encoder that sees the image masked
  by 1 - foreground mask, with a background RNN transition; rendering as in SPAIR, with objects
  composited in parallel and combined with the background (Sec. 3.1, p. 4, Alg. 3, p. 14).
- Training: ELBO (Eq. 9), reparameterisation for continuous, Gumbel-Softmax for z_pres; the
  authors say these work better than SQAIR's VIMCO/IWAE (Sec. 3.2, p. 5).
- Capacity limit: at most H x W objects can be discovered per step (8 x 8 = 64 in the synthetic
  runs) (Sec. 5.1, p. 7, App. C.2, p. 17).

## Assumptions

- A1: Objects move only a short distance between frames (no teleporting), which tracker attention relies on (Sec. 3.2, p. 4).
- A2: Objects are small enough that a grid cell proposes at most one per step and an object fits a glimpse; scale is constrained to a range around the true object size (App. E, p. 22, Sec. 3.1, p. 3).
- A3: Consecutive frames are available, so propagation can use the previous latent (Sec. 3.1, p. 3).
- A4: The tracked-object count per frame is below the discovery grid capacity (H x W), otherwise the surplus is found over later frames (Sec. 5.1, p. 7, App. C.2, p. 17).
- A5: Evaluation is on synthetic scenes (moving dSprites/MNIST, 64x64) plus one natural CCTV set; object size differs little within a dataset (Sec. 5, pp. 6-9).

## Claims

- C1: At 2-4 objects (VLD) and 8-11 (LD) SCALOR's MOTA is 93.8% / 92.5% on dSprites and 94.8% / 85.9% on MNIST, vs SQAIR 72.5% / 20.2% (dSprites) and 78.5% (MNIST VLD); SQAIR could not be made to work at higher densities [A1, A2, A3, A5] (Sec. 5.1, Fig. 2, Table 1, pp. 6-7, p. 15).
- C2: SCALOR's dSprites results degrade little with density: MOTA 93.5% (MD, 18-24 objects), 92.8% (HD, 50-64), 84.6% (VHD, 90-110), with precision at least 96.3% and recall 88.1-98.9% throughout [A1, A2, A3, A4, A5] (Sec. 5.1, Table 1, p. 7, p. 15).
- C3: In the VHD case the first frame contains about 90 objects but the 8x8 grid can propose at most 64, so the rest are found in later frames, which explains the lower VHD score [A4] (Sec. 5.1, App. C.2, p. 7, p. 17).
- C4: Ablating the propagation attention and the rejection on dSprites with 6-36 objects: with neither, the propagation rate falls to about 30% (objects rediscovered each frame); with attention only the rate reaches about 95% but objects are still rediscovered (Fig. 8b); rejection alone makes the rate converge to 1; both together give more accurate boxes, which the paper states without a figure [A1, A2, A3] (Sec. 5.3, Fig. 8a, Fig. 8b, p. 10).
- C5: Per-frame inference time of SCALOR stays roughly flat as the number of objects (and discovery capacity) goes from 4 to 64, whereas SQAIR's grows linearly to about 2.3 s at 64; SQAIR's capacity is set equal to SCALOR's grid cells for this test [A2, A3] (Sec. 5.3, Fig. 8c, p. 10).
- C6: Trained on MNIST VLD, SCALOR reaches lower MSE than SQAIR and does so orders of magnitude faster in training time [A5] (Sec. 5.3, Fig. 8d, p. 10).
- C7: Per-pixel NLL and MSE (Table 2): SCALOR is better than VRNN on dSprites MSE at all densities (e.g. 0.0015 vs 0.0190 at HD); NLL is below VRNN's on dSprites (22.16-22.88 vs 22.33-23.30) but mixed on MNIST MD (7.82 vs 7.71) [A5] (App. B, Table 2, p. 15).
- C8: A dynamic background does not harm tracking: MOTA 91.9% with a dynamic background (SCALOR-BG), comparable to the no-background settings (dSprites VLD-HD 92.5-93.8%, VHD 84.6% in Table 1, density of the BG run not stated); the authors believe conditioning the background on foreground latents lets the two modules cooperate [A5] (Sec. 5.1, Table 1, p. 8, p. 15).
- C9: Generalisation: a model trained on 15-25 objects is tested on 50-60 objects, and one trained on length-10 sequences on length 20 (MOTA 92.3%), shown qualitatively for crowding and unseen digits [A5] (App. C.4, Fig. 12-13, Table 1, p. 15, p. 17).
- C10: On Grand Central Station CCTV pedestrians (128x128, 10-frame sequences, density about LD-HD), SCALOR tracks pedestrians with consistent ids and segments each one; there are no ground-truth trajectories so only NLL is given: 28.30 vs sequential VAE 27.59 and VRNN 27.79, i.e. comparable generation quality [A5] (Sec. 5.2, Fig. 7, pp. 9-10, App. D, p. 18).
- C11: In conditional generation on the natural scenes (Fig. 14) the appearance of generated objects is inconsistent and segmentation masks deform into a different shape, which the authors suggest may stem from imperfect inference [A5] (Sec. 5.2, p. 9, Fig. 14, p. 18).

## Implementation notes

- Grid: 8 x 8 discovery cells for 64x64 synthetic frames (source: Sec. 5.1, p. 7).
- Natural-scene input 128x128, sequences of length 10, every 7th frame treated as consecutive, 400k frames (360k train); scale range: width 5.2-11.7 px, height 12.0-28.8 px (source: App. D-E, p. 18, p. 22).
- Synthetic scale range: half to 1.5 times the true object size (source: App. E, p. 22).
- RMSprop; batch 20 / lr 4e-5 (natural), 16 / 5e-4 (synthetic); image std 0.1 (natural) and 0.2 (synthetic); z_pres discovery prior 0.1 annealed to 1e-3 (natural) or 1e-4 (synthetic); temperature 1.0 to 0.3 after 20k iterations (source: App. E, p. 22).
- Rejection threshold tau: value not stated (source: assumption, Alg. 1, p. 13 names it only as a hyper-parameter).
- Evaluation uses a MOT distance threshold of twice the object size (source: Sec. 5.1, p. 7).
- Full architecture was to be released with the authors' code (source: App. E, p. 22, no URL read).

## Limitations / open questions

- Discovery capacity is bounded by the grid; objects beyond it are only found later (App. C.2, p. 17).
- Objects densely packed in one local region are also found over several frames (App. C.2, p. 17).
- Authors' future work: more background structure and interactions between objects and background (Sec. 6, p. 10).
- Open question: all synthetic objects are 8-14 px-scale shapes on 64x64; behaviour on 2-6 px objects is untested.
- Open question: tau and the high initial propagation bias are tuned by hand; how sensitive are they? The paper does not report it.
- Open question: Fig. 8c compares against SQAIR with discovery capacity matched, so it shows scaling not absolute speed.

## Related

- related [[crawford2019spatially]]: parallel grid-cell proposals as in SPAIR, but made temporal with tracker RNNs and proposal-rejection.
- related [[lin2020space]]: SPACE (cited as parallelising SPAIR's latent inference) is the single-image counterpart (Sec. 4, pp. 5-6).
- related [[locatello2020slot]]: slot-based alternative that fixes the object count in advance.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
