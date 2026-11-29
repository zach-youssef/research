---
id: yang2021grouping
title: Self-supervised Video Object Segmentation by Motion Grouping
authors: [Charig Yang, Hala Lamdouar, Erika Lu, Andrew Zisserman, Weidi Xie]
year: 2021
venue: ICCV 2021 (arXiv v2 read)
url: https://arxiv.org/abs/2104.07658
arxiv: 2104.07658
doi:
pdf_sha256: d4df85430506d3878f55345beffe01d8569e52052fbbc1730578e98eb0dbf5a4
tags: [motion-segmentation, optical-flow, slot-attention, self-supervised, video-object-segmentation, common-fate, unsupervised-object-discovery]
area: segmentation
area2: object-centric
status: read
read: 2026-11-28
---

# Self-supervised Video Object Segmentation by Motion Grouping

## TL;DR

Segments the moving object from a precomputed optical-flow frame alone, with a slot-attention-style
binder (2 learnable queries) trained to reconstruct the flow as a mix of two layers. Reaches 68.3
J on DAVIS2016 without labels at 0.012 s per frame (flow excluded); only foreground vs background.

## Problem

Unsupervised video object segmentation in practice relies on supervised pretraining (two-stream
networks, large external datasets), and appearance alone cannot separate camouflaged objects from
their background (Sec. 1, Sec. 2, pp. 1-2). The paper wants a completely annotation-free model
that exploits the Gestalt common-fate cue (pixels with similar optical flow form a group) using
only flow as input (Sec. 1, p. 2).

## Method

- The model maps one flow frame I (t to t+n) to N = 2 layers, each a flow reconstruction plus an
  opacity mask; the layers are composited linearly with softmaxed masks to reconstruct the input
  flow (Eq. 1-2, Sec. 3, p. 3).
- Three parts (Sec. 3.1, p. 3, Fig. 2, p. 4): a CNN encoder on the flow rendered as a 3-channel
  colour image (standard flow visualisation); an iterative binding module, which is slot attention
  with 2 learnable query vectors (foreground, background) in place of Gaussian-sampled slots,
  with learned positional encodings, attention normalised over slots (Eq. 4-7, pp. 3-4); and a
  CNN decoder that decodes each slot, broadcast onto a 2D grid with a positional encoding, to a
  flow layer and an alpha mask (Sec. 3.1, p. 4).
- Reconstruction loss: pixel-wise L2 between input and reconstructed flow (Eq. 8, p. 4). Entropy
  loss on the two masks pushes them towards binary (Eq. 9, p. 4).
- Camera or background motion: instead of estimating a homography or camera motion, Instance
  Normalisation in the encoder and decoder, so that the channel mean is dominated by the large
  homogeneous background motion, separating background from foreground motion (Sec. 3.1, pp. 4-5).
- Static objects and tiny motions: training uses flows from several frame gaps
  n in {-2,-1,1,2} (FBMS59: {-6,-3,3,6}), and a permutation-invariant consistency loss between the
  alpha masks of two randomly drawn gaps, taking the lower of the two slot permutations
  (Sec. 3.2, p. 5, Sec. 4.3, p. 6). Inference uses a single-step flow only (Sec. 3.2, p. 5).
- Total loss 1e2 * recon + 1e-2 * consistency + 1e-2 * entropy (Eq. 10, p. 5).
- Why it works, per the authors: reconstruction is limited to a linear composition of per-layer
  slot vectors, a bottleneck that favours homogeneous motion and little redundancy between slots
  (Sec. 3.3, p. 5).

## Assumptions

- A1: Objects of interest move with similar optical flow within the object and differently from the background (common fate) (Sec. 1, p. 2).
- A2: The scene splits into exactly one moving-object layer and one background layer (N = 2) (Sec. 3, p. 3, Sec. 5.4, p. 7).
- A3: Optical flow is precomputed by an off-the-shelf estimator (RAFT, PWC-Net or ARFlow) and is of reasonable quality (Sec. 4.3, p. 6, Sec. 5.4, p. 7).
- A4: The training and evaluation data are natural videos in which the object moves independently of the camera at least in some of the sampled frame gaps (reader's inference, Sec. 3.1, p. 4, Sec. 3.2, p. 5).

## Claims

- C1: On DAVIS2016, the flow-only model reaches J = 68.3 (RAFT flow), +9.1 over the best prior self-supervised method CIS (59.2, no post-processing; CIS with post-processing gets 71.5 on DAVIS, above it); the other self-supervised numbers are SAGE 42.6, NLC 55.1, CUT 55.2, FTS 55.8 [A1, A2, A3] (Table 2, p. 7, Sec. 5.2, p. 6).
- C2: On SegTrackv2 the model gets 58.6 and on FBMS59 53.1 (J), which is below NLC (67.2) on SegTrackv2 and SAGE (61.2) on FBMS59, and ahead of CIS without post-processing (45.6, 36.8), but CIS with post-processing is higher on all three benchmarks (71.5 DAVIS / 62.0 STv2 / 63.5 FBMS) [A1, A2, A3] (Table 2, p. 7).
- C3: The model runs at 0.012 s per frame (over 80 fps) with 4.77M parameters, excluding optical-flow computation, and needs no post-processing (multi-step flow, multi-crop, temporal smoothing, CRF), which cost previous approaches over 10 s in total [A3] (Table 2, p. 7, Sec. 5.2, p. 6).
- C4: Flow quality matters: with the same architecture, RAFT gives 68.3 J on DAVIS2016, PWC-Net 63.7 and the self-supervised ARFlow 53.2 [A3] (Table 1, p. 7).
- C5: Removing the consistency loss and entropy loss drops DAVIS J from 68.3 to 48.0; removing only the entropy loss gives 60.3, only the consistency loss 51.2 [A3] (Table 1, p. 7, Sec. 5.1, p. 6).
- C6: Instance normalisation helps at both settings: with T = 3, 65.8 with IN vs 63.3 without; with T = 5, 68.3 with IN vs 64.5 without. T = 5 beats T = 3 with IN, and T = 8 did not converge in the same number of training steps [A3] (Table 1, p. 7, Sec. 5.1, p. 6).
- C7: Initialising the queries from a Gaussian as in slot attention could not be trained by the authors; learnable query embeddings were used instead [] (Sec. 3.3, p. 5).
- C8: On camouflaged animals (MoCA, 88 locomoting sequences, 4803 frames after the authors' filtering), the model fine-tuned self-supervised from a DAVIS-pretrained model gets J = 63.4 and mean success rate 0.484, vs CIS 49.4 / 0.311, and is comparable in J to supervised MATNet (64.2) without RGB input [A1, A2, A3] (Table 3, p. 8, App. B, pp. 12-13).
- C9: A multi-object limit: the model assigns all independently moving objects to one layer, and the benchmarks (FBMS59, SegTrackv2) merge several objects into one foreground; with only a subset moving, flow-only input struggles to find all objects [A2] (Sec. 4.2, p. 6, Sec. 5.2, p. 6, Sec. 5.4, p. 7).
- C10: Reported failure modes: uninformative or incomplete flow (partial-motion animal on MoCA), and noisy or low-quality flow (a splash caused by a person is included in the segment) [A3] (Sec. 5.4, p. 7, Fig. 4, p. 8).

## Implementation notes

- Encoder and decoder are VGG-style (5x5 convs with instance norm and ReLU; 4.77M parameters in total); input flow resized to 128x224, converted to a 3-channel image and normalised to [-1, 1] (source: Table 4, p. 12, Sec. 4.3, p. 6).
- Iterative binding: T = 5 iterations, 2 learned queries, GRU update, residual MLP, key/value projections of 256 dims, per-iteration LayerNorm (source: Sec. 4.3, p. 6, Fig. 5, p. 13).
- Training: batch 64 (32 flow pairs for the consistency loss), Adam, lr 5e-4 with 200 warm-up steps and halved every 8e4 iterations, entropy and consistency scales multiplied by 5 at each decay, about 300k iterations (source: App. A.3, p. 12).
- Flow is extracted at the original image resolution then resized; benchmarks are evaluated by upsampling predicted masks (source: Sec. 4.3, p. 6).
- Training frames for the benchmarks other than MoCA: the benchmark's own videos, internal learning without labels (source: choudhury2022guess Sec. 3.3, p. 6 and App. C.1, p. 21, which describe MG as trained this way).
- The full code is said to be in the submitted source and to be released; not consulted (source: App. A.2, p. 12).
- The cost of computing flow (RAFT, PWC-Net, ARFlow) is not reported; runtimes exclude it (source: Table 2 caption, p. 7).

## Limitations / open questions

- Only two layers, foreground and background; several independently moving objects get one layer (Sec. 5.4, p. 7).
- Motion only; RGB is not used, which limits segmentation when flow is uninformative; the authors say a two-stream extension would be possible (Sec. 5.4, p. 7).
- Sensitive to flow quality; joint optimisation of flow and segmentation is suggested (Sec. 5.4, p. 7).
- Open question: static objects are handled only through longer frame gaps in training; a permanently static object (e.g. a HUD) has no flow signal at all, and the paper has no experiment on it.
- Open question: objects of 2-6 px are far below the 128x224 working resolution, and no small-object analysis is given.

## Related

- uses [[locatello2020slot]]: the iterative binding is slot attention with learnable queries and a GRU update (Sec. 3.1, p. 3).
- related [[delfosse2023continuity]]: also uses motion as the signal for object representation learning.
- related [[seitzer2023bridging]]: object-centric learning on real data, with feature rather than flow reconstruction.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
