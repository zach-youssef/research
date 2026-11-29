---
id: elsayed2022savi
title: "SAVi++: Towards End-to-End Object-Centric Learning from Real-World Videos"
authors: [Gamaleldin F. Elsayed, Aravindh Mahendran, Sjoerd van Steenkiste, Klaus Greff, Michael C. Mozer, Thomas Kipf]
year: 2022
venue: NeurIPS 2022
url: https://arxiv.org/abs/2206.07764
arxiv: 2206.07764
doi:
pdf_sha256: 1841ddcef4701ac32659127f89a88518290ab3afd6693a6c425bb7d33e181db2
tags: [object-centric, slot-attention, video, depth, optical-flow, tracking, moving-camera, lidar, data-augmentation, conditioning]
area: object-centric
area2: segmentation
status: read
read: 2026-11-28
---

# SAVi++: Towards End-to-End Object-Centric Learning from Real-World Videos

## TL;DR

SAVi++ trains SAVi on (sparse) depth instead of optical flow, with a ResNet-34 plus transformer
encoder and crop augmentation: MOVi-E mIoU 30.7 -> 47.1, and cars are tracked on Waymo Open from
LiDAR depth (box mIoU 49.7). Slots are initialised from first-frame boxes; unconditional is qualitative.

## Problem

SAVi predicts optical flow, so static objects, which are most objects, give no signal, and camera
motion changes the flow field in ways that are hard to model; it fails on MOVi-D/E (Sec. 1, p. 2,
Sec. 3.2, pp. 4-5). RGB reconstruction gives colour clustering on complex textures (Sec. 3.2, p. 4).
The paper asks whether depth, plus better scaling practices, bridges to real video.

## Method

- Architecture is SAVi: an encoder, Slot Attention corrector, transformer predictor to the next
  step's slots, and a per-slot decoder with alpha masks; the slots are recurrent over frames
  (Sec. 3.1, pp. 3-4, Fig. 2, p. 4).
- Target: depth image d, log-transformed log(1+d), regressed with squared error through the alpha
  mixture; with several targets (depth and flow) they are channel-concatenated. Sparse LiDAR depth:
  pixels without a valid point are ignored in the loss (Sec. 3.2, p. 5, App. C, p. 17).
- Encoder: ResNet-34 with stride-1 root convolution and no max-pool (backbone stride 8, vs 32),
  group norm instead of batch norm, then a 4-block transformer encoder (Sec. 3.2, p. 5, App. D.1,
  p. 17).
- Augmentation: Inception-style random crop (aspect 0.75-1.33), same crop for all frames of a
  clip, with flow and depth adjusted (Sec. 3.2, p. 5, App. D.1, p. 18).
- Conditional setting: slots of frame 1 are initialised from ground-truth first-frame bounding
  boxes through an MLP; unconditional: K learned initial slot vectors (Sec. 3.1, p. 4, App. D.1,
  p. 18). Corrector and predictor widths 256, one slot-attention iteration per frame (App. D.1, p. 17).
- Training: 6-frame sub-sequences, 24 slots on MOVi / 11 on Waymo, batch 64, Adam, 500k steps
  (300k for the ablation), lr 2e-4 with 2500 warmup and cosine decay, grad-norm clip 0.05;
  MOVi at 128x128, Waymo 128x192 (Sec. 4, p. 6, App. C, p. 17).
- Metrics: FG-ARI and mIoU (DAVIS-style, order-sensitive, measures use of conditioning) on MOVi,
  24-frame eval, second frame onward; Waymo: centre-of-mass (CoM) distance, bounding-box recall and
  box mIoU via a readout MLP on slots (stop-gradient) (Sec. 4.1, Sec. 4.3, pp. 6-9, App. F, pp. 20-21).

## Assumptions

- A1: Slots of the first frame are initialised from ground-truth bounding boxes of the objects (conditional setting), so each slot's identity is given; the metrics are order-sensitive (Sec. 4.1, p. 6, App. F.1, p. 20).
- A2: A per-pixel depth signal (dense, or sparse LiDAR) is available as a target during training; no segmentation or tracking labels are used (Sec. 3.2, p. 5, Sec. 4.3, p. 8).
- A3: Training sub-sequences are 6 frames, and slot count K is fixed (24 MOVi, 11 Waymo) (Sec. 4, p. 6).
- A4: Frames are low-resolution (128x128 or 128x192; SAVi++ HR 256x384) (Sec. 4, p. 6, Table 2, p. 9).
- A5: Scenes have 3-10 up to 10-20 objects (MOVi-C to E) or road-scene objects dominated by cars, with diverse 3D-scanned or real appearance (Sec. 4, p. 6, Table 4, p. 16).
- A6: The encoder and decoder are trained from scratch end to end (a ResNet-34 plus transformer), not a frozen pretrained network (reader's inference, Sec. 3.2, p. 5, App. D.1, p. 17).
- A7: Waymo training and evaluation ignore ground-truth boxes covering 0.5% or less of the first sampled frame, so small objects are excluded from the Waymo results (App. E, p. 20).

## Claims

- C1: With first-frame box conditioning SAVi++ beats SAVi on MOVi-C/D/E: mIoU 45.2/48.3/47.1 vs 43.1/22.7/30.7, FG-ARI 81.9/86.0/84.1 vs 77.6/59.6/55.3 (5 seeds) [A1, A2, A3, A4, A5] (Table 1, p. 7).
- C2: SAVi++ beats the bounding-box-copy baseline (mIoU 12.3/42.8/32.9) and a learned box-propagation baseline without visual input (22.9/26.7/24.1), so it is not just using dataset biases; k-Means on depth/flow gets under 11 mIoU [A1, A5] (Table 1, p. 7).
- C3: The MOVi ablation (Fig. 4b, bars only, no numbers; 300k steps, 5 seeds, validation mIoU) is cumulative: removing the transformer encoder ("w/o Trans.") reduces quality only a little; also removing augmentation ("w/o Trans. & Aug.") makes a substantial difference on MOVi-D/E and only a mild one on MOVi-C; also removing depth targets ("w/o Trans. & Aug. & Depth") reduces it further and is catastrophic on MOVi-E [A1, A2, A5] (Sec. 4.2, p. 7, Fig. 4b, p. 8, App. C, p. 17).
- C4: Training on depth targets alone (without flow) still segments and tracks well, especially on MOVi-D/E; jointly predicting flow with depth is hard under camera motion (MOVi-E) [A1, A2, A4] (Sec. 4.2, p. 7, Fig. 4b, p. 8).
- C5: On Waymo Open with sparse LiDAR depth, conditional SAVi++ reaches CoM 4.4, box mIoU 49.7, recall 96.5 (10-frame sequences, 3 seeds); SAVi (RGB) gets 21.5/7.9/95.8, SAVi (depth) 24.7/10.3/97.4, box-copy 5.0/44.3, box propagation 5.1/38.5; a higher-resolution variant (256x384) gets 3.9/51.9; a supervised box-head variant gets 1.1/67.6 [A1, A2, A3, A4, A5, A7] (Table 2, p. 9, App. E, p. 20).
- C6: On Waymo, trained only on 6 frames with no tracking supervision, SAVi++ often tracks objects consistently over longer sequences until they leave the scene (Fig. 6 shows a sequence to t=25, a reader's reading of the axis; the paper gives no frame count); freed slots then tend to re-bind to unexplained or new objects, so the authors say the reported tracking metrics underestimate it (no metric accounts for re-binding); qualitative [A1, A2, A3, A4, A7] (Sec. 4.3, p. 9, Fig. 6, p. 9).
- C7: On Waymo, additive Gaussian noise (std 10, 20, 40 cm) on the sparse LiDAR depth targets leaves tracking largely unaffected: CoM 4.2-4.4, box mIoU 49.7-50.1. Missing points, monocular depth estimates and systematic bias were not tested; the authors call this "an initial sign" [A1, A2, A4, A7] (Sec. 4.3, p. 9, Table 5, p. 16, Sec. 4.4, p. 10).
- C8: Without box conditioning (learned initial slots, a simplified ResNet-only encoder) SAVi++ still gives qualitatively good object decompositions on Waymo and beats SIMONe (CoM 6.9 vs 7.4 with Hungarian matching, 12-frame sequences, depth-loss SIMONe), though tracking is less consistent and slots also cover scene elements and background [A2, A3, A5, A7] (Sec. 4.3, p. 9, Fig. 5, p. 8, Fig. 8, p. 15, Sec. 4.4, p. 10).
- C9: Per category on Waymo: cars (15,350 objects) CoM 4.2, box mIoU 52.5; pedestrians (2,102) 6.4, 27.0; cyclists (275) 1.9, 42.2; recall 95-99%. The paper reads this as not overfitting to car-like blobs [A1, A2, A4, A5, A7] (Table 4, p. 16, App. E, p. 20).
- C10: On the simpler MOVi-A/B, SAVi++ is not better than SAVi: MOVi-A mIoU 76.1 vs 82.3 (FG-ARI 98.2 vs 96.8), MOVi-B mIoU 25.8 vs 44.5 (48.3 vs 73.9 FG-ARI, high variance). The authors attribute this to the scaling strategy overfitting simple domains, and say depth helps little when all objects move [A1, A5] (Table 3, p. 16, App. B, p. 16).
- C11: A naive SIMONe on Waymo fails and predicting sparse depth instead of RGB helps it noticeably, evidence that depth suits object emergence [A2] (Sec. 4.3, p. 9, Fig. 5, p. 8).
- C12: Training SAVi++ takes about two days on 8 TPUv4 chips (32 GiB each) for 500k steps [A3, A4] (App. C, p. 17).

## Implementation notes

- Log transform log(1+d), d the distance to the camera; stronger weight on close objects, found crucial in early experiments (source: Sec. 3.2, p. 5, App. C, p. 17).
- LiDAR projection: x, y, z points of the car's frame converted to range from the car, projected with calibration; augmentation applied to the 2D point tuples, and points that fall outside the crop are dropped (source: Sec. 3.2, p. 5, App. D.1, p. 18).
- Crop minimum area: 20% of frame on MOVi, 75% on Waymo, aggressive crop best on synthetic data (source: App. D.1, p. 18).
- Waymo: 20 s videos at 10 fps subsampled to 5 fps; front camera only; ground-truth boxes under 0.5% of the first frame's area are dropped (source: Sec. 4, p. 6, App. E, p. 20).
- Optical-flow targets are rendered to 3 RGB channels (source: App. C, p. 17).
- Unconditional Waymo models use ResNet features without the transformer (source: App. D.1, p. 17).
- Code: JAX/Flax; no repository URL given in the paper text read (source: App. C, p. 17; project page https://slot-attention-video.github.io/savi++/ on p. 1).
- Baseline hyperparameters (SIMONe, CRW with ResNet-18, k-means over 7 dims) are in App. D.2, pp. 18-19 (source: App. D.2).

## Limitations / open questions

- Relies on box conditioning in frame one; unconditional results only qualitative (Sec. 4.4, p. 10).
- Relies on ground-truth depth or flow-like signals for training (Sec. 4.4, p. 10).
- Waymo is road scenes of cars; "in the wild" video (DAVIS, Kinetics) is more complex; objects that disappear and return are not re-captured by the same slot (Sec. 4.4, p. 10).
- Quantitatively still lags supervised models (Sec. 4.4, p. 10, Table 2, p. 9).
- Table 1 compares to CRW only on mIoU (FG-ARI not reported) and SAVi++ is equal on MOVi-E (47.1 vs 47.5) (Table 1, p. 7).
- Open question: a shmup has no depth sensor; would a fixed layer or depth estimate give the same cue, or would frozen-feature targets (see [[zadaianchuk2023videosaur]]) do better?
- Open question: tiny objects: resolution is 128x128 with stride 8 and untested for very small bodies.
- Open question: MOVi-B shows a collapse with seed variance 15.7; unclear what the scaling changes break.

## Related

- extends [[kipf2022conditional]]: SAVi with depth targets, a stronger encoder and augmentation.
- uses [[locatello2020slot]]: the Slot Attention corrector.
- related [[zadaianchuk2023videosaur]]: a later model that replaces depth/flow with frozen-feature similarity and compares against SAVi.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
