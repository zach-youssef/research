---
id: lin2020improving
title: Improving Generative Imagination in Object-Centric World Models
authors: [Zhixuan Lin, Yi-Fu Wu, Skand Peri, Bofeng Fu, Jindong Jiang, Sungjin Ahn]
year: 2020
venue: ICML 2020 conference paper
url: https://arxiv.org/abs/2010.02054
arxiv: 2010.02054
doi:
pdf_sha256: edf070c32491fd02455125c981f30012fccc82a0a87fdd8beafe3a41f6084865
tags: [world-model, object-centric, g-swm, imagination, interaction, occlusion, multimodal, grid-cells, video]
area: object-centric
area2: world-models
status: read
read: 2026-11-28
---

# Improving Generative Imagination in Object-Centric World Models

<!-- Version read: arXiv v1 (5 Oct 2020). The PDF prints no venue; published at ICML 2020, PMLR 119:6140-6149 (proceedings.mlr.press/v119/lin20f.html), checked by the supervisor. -->

## TL;DR

G-SWM keeps SCALOR's grid-cell discovery and per-object propagation and adds depth-aware graph
interaction, an attention crop for situation-awareness and a state latent for multimodal futures.
It rolls out up to 16 bouncing balls with lower position error than SCALOR and STOVE.

## Problem

Earlier object-centric world models each cover only some abilities (discovery, interaction,
occlusion, scalability, background; Table 1, p. 1), and their generation (imagination) quality
was mostly not studied, as detection and tracking were the focus; multimodal uncertainty and
situation-awareness were missing (Sec. 1, pp. 1-2).

## Method

- Base: SCALOR's architecture (foreground objects plus a background context latent, propagation
  and discovery); per step the model keeps the K objects with highest presence from the union of
  discovered and propagated ones (Sec. 2, p. 2). Discovery is an H x W grid of per-cell latents
  inferred in parallel by a fully convolutional net, and used at inference only: the discovery
  prior is fixed (Sec. 2, p. 2; App. A.3, p. 13).
- Versatile propagation (V-Prop): an object-state RNN per object whose input includes an
  object-object interaction encoding and an object-context encoding (Eq. 2, Sec. 3.3, p. 3).
- Interaction and occlusion: a GNN-style pairwise encoding with softmax weights over other objects
  that also takes each object's depth, so one module handles collision and occlusion (Eq. 3,
  Sec. 3.3.1, pp. 3-4).
- Situation awareness: a glimpse of the generated background around the object (spatial
  transformer, size set by a hyperparameter s^ctx) encoded by a CNN, called attention on
  environment (AOE) (Eq. 4-5, Sec. 3.3.2, p. 4).
- Multimodal uncertainty: a high-level state latent per object, from a Gaussian whose parameters
  come from the object-state RNN; attribute latents (position deviation, depth, presence, what)
  are generated from it (Eq. 6, Sec. 3.3.3, pp. 4-5). Positions are updated as deviations (Sec. 2, p. 2).
- Inference: context posterior from the image; propagation posterior replaces the attribute
  factor by the prior to stop the model ignoring the state latent; rejection as in SCALOR and the
  curriculum from SILOT; an auxiliary KL pushing z_pres towards a Bernoulli with tiny p helps
  remove duplicate propagation (Eq. 7-10, Sec. 3.4, p. 5).
- Training: ELBO, Adam, Gumbel-Softmax for z_pres, batch 16 (App. B.1, p. 14).

## Assumptions

- A1: Scenes are 2D (or simple rendered 3D) with a few to 16 similar objects of one size class on mostly plain backgrounds (Sec. 5, pp. 6-8).
- A2: At most K objects are kept per step (K = 10 in the 2 Layer setting) (Table 9, p. 16).
- A3: Training sequences are short (20 steps, 10 for the maze) and rollouts condition on 10 ground-truth frames (5 for maze and single-ball) (Sec. 5.1-5.2, pp. 6-7, App. D, p. 17).
- A4: During generation no new objects are discovered after the first step and z_pres is set to 1 for all objects (App. D, p. 17).
- A5: Scores are Euclidean centre-position error on synthetic data, with 5 seeds; the best validation checkpoint is used (Sec. 5.1, p. 6, App. D, p. 17).

## Claims

- C1: In 100-step rollouts conditioned on 10 frames, position error summed over the first 10 predicted steps is: Interaction 0.242 for G-SWM vs 1.004 SCALOR and 0.411 STOVE; Occlusion 0.072 vs 0.272 and 0.387; 2 Layer 0.212 vs 1.012; 2 Layer-D 0.535 vs 1.208; STOVE could not detect objects in the 2 Layer settings (no number) [A1, A2, A3, A4, A5] (Sec. 5.1, Table 2, Fig. 5, pp. 6-7).
- C2: The 2 Layer-D setting (dense: 8 balls per depth layer, 16 in total) is the paper's scalability test; SCALOR scales to it and handles occlusion through z_depth but fails the collisions (balls slow down and stop), while G-SWM scales and handles interaction and occlusion together [A1, A2, A3, A4, A5] (Sec. 5.1, pp. 6-7).
- C3: STOVE handles 3-ball Interaction and Occlusion but not the 2 Layer settings: the authors blame missing occlusion handling and a non-scalable LSTM-based detector [A1, A2, A3, A4] (Sec. 5.1, p. 6).
- C4: Tracking MOTA (IoU 0.5) on bouncing balls: G-SWM 0.987 / 0.992 / 0.997 / 0.976 (Interaction, Occlusion, 2 Layer, 2 Layer-D) vs SCALOR 0.969 / 0.945 / 0.969 / 0.950; STOVE best on Interaction (0.998) and 0.962 on Occlusion [A1, A2, A3, A4, A5] (App. E, Table 10, p. 19).
- C5: With multimodal uncertainty (state latent) removed (G-SWM-D), SCALOR and STOVE all fail to reproduce a ball that randomly turns left or right (100 samples); G-SWM produces cleaner trajectories [A1, A3, A4] (Sec. 5.2, Fig. 3, p. 6, p. 7).
- C6: In the maze dataset (3 or 4 agents), the paper ablates the state latent (MU), attention on environment (AOE) and situation awareness (SA); it calls w/o MU and w/o SA "clearly underperforming", and w/o AOE (full context encoded without attention) eventually reaches a similar level as the full model but takes much longer to converge. In Fig. 6's left panel (agents still within corridors over 100 steps) the SA ablation lowers the count; in the right panel (convergence during training, metric averaged over the first 10 generation steps) w/o SA ends at about 2.4 vs about 3.2 for the full model and w/o MU somewhat lower (values read off the plot) [A1, A3, A4] (Sec. 5.2, Fig. 6, pp. 7-8).
- C7: In a 3D CLEVR-like ball-collision dataset, G-SWM generates plausible occlusion and collision (including between objects at the same depth), while OP3 gives blurry images and cannot model the ball movement and SCALOR lacks interaction; G-SWM generates a cylinder in place of the purple cube, which the authors suggest may be because the cube spins when hit in the ground truth, qualitative only [A1, A3, A4] (Sec. 5.3, Fig. 7, p. 8).
- C8: SILOT, a model similar to SCALOR with a simple distance-based interaction module, handles frequent occlusion and scales, but not ball collisions in Interaction, 2 Layer and 2 Layer-D [A1, A3, A4] (App. E, Fig. 8, p. 18).
- C9: The paper's own hyperparameters for the 2 Layer data: 64x64 images, 4x4 discovery grid, 16x16 glimpse, K = 10 selected objects, rejection IoU threshold 0.8, discovery dropout 0.5, auxiliary KL p = 1e-10 [A1, A2] (App. B.3, p. 14, Table 9, p. 16).

## Implementation notes

- Table 9 lists the 2 Layer hyperparameters; "for other experiments are similar", so K and the grid for the 16-ball 2 Layer-D run are not given (source: App. B, p. 14, Table 9, p. 16).
- Training steps: 160k (Interaction, Occlusion, 2 Layer), 120k (2 Layer-D), up to 500k (maze) (source: App. D, p. 17).
- Adam lr 1e-4 (5e-5 for maze, where the foreground gradient is cut for 500 steps and the background learned first); batch 16; gradient clip 1.0 (source: App. B.1, p. 14).
- All RNNs LSTM(128, 128); networks use CELU and group norm; Conv^disc is a ResNet18 truncated after block 3 (source: App. B.2, p. 14, Table 3, p. 15).
- Training sequence length schedule [2:20:2] and curriculum milestones [10k:90k:10k] (source: Table 9, p. 16).
- Authors' code or a project page: not read (source: abstract page, p. 1).
- Tracking MOTA uses IoU threshold 0.5 (source: App. E, p. 18).

## Limitations / open questions

- Authors' future work: resolve weaknesses of spatial-attention-based object models and add a temporal discovery model (Sec. 6, p. 8).
- Only balls, a maze and a CLEVR-like scene; at most 16 objects of one size class; no real video.
- Generation uses no new-object discovery (App. D, p. 17), so imagining objects entering is untested.
- Open question: the compute per frame is not reported; the paper only says it "scales" (Sec. 5.1, p. 6).
- Open question: SCALOR's collision failure suggests tracking-style latents need explicit interaction for imagination; whether this matters for pure detection and tracking (our use) is not tested.

## Related

- extends [[jiang2020scalor]]: inherits SCALOR's propagation-discovery architecture and adds interaction, situation-awareness and multimodal state latents.
- related [[crawford2019spatially]]: SPAIR, the grid-cell discovery that SCALOR and SILOT build on.
- related [[lin2020space]]: SPACE, cited for the spatially parallel grid-cell discovery.
- related [[locatello2020slot]]: slot attention is a different (non grid-cell) object representation.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
