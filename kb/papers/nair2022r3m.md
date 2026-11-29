---
id: nair2022r3m
title: "R3M: A Universal Visual Representation for Robot Manipulation"
authors: [Suraj Nair, Aravind Rajeswaran, Vikash Kumar, Chelsea Finn, Abhinav Gupta]
year: 2022
venue: CoRL 2022 (arXiv v3 read)
url: https://arxiv.org/abs/2203.12601
arxiv: 2203.12601
doi:
pdf_sha256: 635b0685d27a30837bbddcb33f19c35c80a2d018bb57f16955ff4077e137d06c
tags: [pretraining, visual-representation, robot-manipulation, ego4d, time-contrastive, frozen-features, behavior-cloning]
area: representation-learning
area2:
status: read
read: 2026-11-28
---

# R3M: A Universal Visual Representation for Robot Manipulation

## TL;DR

Pretrains a ResNet on Ego4D video with time-contrastive, video-language and sparsity losses, then
freezes it for BC. Beats scratch by over 20% and CLIP/MoCo/ImageNet by over 10% on 12 simulated tasks
(about 62% success); learns real-apartment tasks from 20 demonstrations.

## Problem

Manipulation policies are usually trained end-to-end from in-domain data, which is data hungry, and no reusable
"ImageNet for robotics" visual model existed (Sec. 1, p. 1). The paper asks whether representations pretrained on
diverse human video can make downstream manipulation learning data efficient (Sec. 1, p. 2).

## Method

- Encoder F_phi maps one frame to an embedding z; pretraining uses Ego4D clips (more than 3,500 hours, with a language
  annotation per clip) (Sec. 3.1-3.2, pp. 3-4).
- Time-contrastive loss: InfoNCE with negative L2 distance as similarity, pulling frames close in time together and
  pushing away frames farther in time or from other videos (Eq. 1, p. 4).
- Video-language alignment: a scorer G_theta(F(I_0), F(I_i), language) is trained with a contrastive loss so that the score
  rises over the clip and matches the right language (Eq. 2, pp. 4-5).
- Regularisation: L1 and L2 penalties on the embedding for sparsity and compactness; total loss
  lambda1 L_tcn + lambda2 L_lang + lambda3 L1 + lambda4 L2 (Eq. 3, p. 5). Random crop applied per video (Sec. 3.3, p. 5).
- Downstream: R3M frozen, state = concat(embedding, proprioception), 2-layer MLP policy behind BatchNorm, behaviour cloning,
  20,000 steps, evaluated every 1,000, best success rate reported, 3 seeds (Sec. 4.1, p. 5).
- Baselines: CLIP (RN50), ImageNet-supervised ResNet50, MoCo (345) from PVR, scratch ResNet50 trained end-to-end by the
  BC loss, plus MoCo-Ego4D and MVP in Sec. 4.4 (Sec. 4.1, p. 5, App. B.4, p. 16).

## Assumptions

- A1: The representation is frozen for downstream learning; no fine-tuning is evaluated (Sec. 4.1, p. 5).
- A2: Downstream learning is behaviour cloning on expert demonstrations with proprioception concatenated, not RL (Sec. 4.1, p. 5, Sec. 5, p. 8).
- A3: Low-data regime: 5/10/25 demonstrations (MetaWorld, Franka Kitchen), 25/50/100 (Adroit), 20 on the real robot (Sec. 4.2, p. 6, Sec. 4.5, p. 8).
- A4: Pretraining data is egocentric human video with language (Ego4D), a different embodiment from the robot; downstream environments are never seen in pretraining (Sec. 4.2, p. 6).
- A5: The representation is single-frame (no history) (Sec. 5, p. 8).
- A6: Simulation tasks are scripted or RL-expert demonstrations rendered to images with randomised object or scene placement, and results are averaged over views, demo sizes and seeds (Sec. 4.2, p. 6, App. B.1-B.3, pp. 15-16).
- A7: R3M comparisons use the authors' own evaluation protocol, so numbers are not comparable to PVR's original setup, which used other proprioception and frame stacking (Sec. 4.1, p. 6, App. B.4, p. 16).
- A8: The from-scratch baseline is a randomly initialised ResNet50 trained by the BC loss, with no augmentation stated (reader's inference, App. B.4, p. 16).

## Claims

- C1: Across 12 simulated tasks in Franka Kitchen, MetaWorld and Adroit, R3M frozen reaches about 62% average success with a few demonstrations, outperforms scratch by more than 20 points and every other pretrained representation (CLIP, ImageNet-supervised, MoCo (345)) by more than 10 points on average; it is best in all 3 environments and on 11 of 12 tasks [A1, A2, A3, A4, A6, A7, A8] (Fig. 4, p. 7, Sec. 4.3, p. 6, Fig. 9, p. 18).
- C2: Scratch learning performs poorly in the low-data regime (roughly 38% over all domains, read from the Fig. 4 plot, vs R3M about 62%); the paper concludes that pretrained representations are essential in low-data imitation and that diverse human video is especially effective [A1, A2, A3, A6, A7, A8] (Fig. 4, p. 7, Sec. 4.3, p. 6).
- C3: The ranking of the baselines is not stable: CLIP is better on MetaWorld and MoCo (345) on Franka Kitchen and Adroit, and the order of MoCo (345) and CLIP changes with the camera view; R3M stays best in every view and every demonstration count [A1, A2, A3, A6] (Sec. 4.3, p. 6, Fig. 8, Sec. C.1, p. 17).
- C4: Ablation of R3M components (success averaged over environments): full 62.4%, no crop augmentation 60.4%, no L1 59.4%, no language alignment 53.2%; language grounding matters most, especially on Adroit (65.0 vs 45.6), L1 helps on Kitchen and MetaWorld, and removing L1 slightly helps on Adroit (66.5 vs 65.0), which the authors suspect is because Adroit uses more demonstrations [A1, A2, A3, A6] (Table 1, Sec. 4.4, p. 7).
- C5: Data alone is not the whole gain: MoCo trained on the same Ego4D frames (MoCo-Ego4D) gets 42.0 on Franka and 54.9 on Adroit vs R3M 53.1 and 65.0, and MVP (ViT-B MAE on Ego-soup) gets 27.0 and 51.4, so the R3M objective adds about 10 points over a same-data, same-compute MoCo, and diverse human video beats static ImageNet frames (34 to 42 on Franka) [A1, A2, A3, A4, A6] (Table 2, Sec. 4.4, p. 7).
- C6: On a real Franka arm in an apartment with 20 demonstrations per task and frozen features, R3M averages 56% over 5 tasks (10 trials each) vs CLIP 24%: Closing Drawer 80 vs 70, Putting Mask in Dresser 30 vs 10, Putting Lettuce in Pan 60 vs 0, Pushing Mug to Goal 70 vs 40, Folding Towel 40 vs 0 [A1, A2, A3, A4] (Table 3, Sec. 4.5, p. 8).
- C7: The gain over baselines persists at every demonstration count (with absolute success rising with more demonstrations) and across the 9 viewpoints in simulation [A1, A2, A3, A6] (Fig. 8, Sec. C.1, p. 17).
- C8: The authors state limits: evaluation is behaviour cloning only, a good representation for RL may differ, and R3M is a single-frame representation [A1, A2, A5] (Sec. 5, p. 8).

## Implementation notes

- Pretraining: ResNet18/34/50 from torchvision; batch of 16 clips, each with 5 frames (initial, final, and 3 in between), initial and final frames drawn from the first and last 20% of the clip; Adam, lr 1e-4; 1M steps in the paper's experiments, 1.5M for released models; lambda1 = lambda2 = 1, lambda3 = lambda4 = 1e-5 (source: App. A.2, p. 14).
- Language head: 5-layer MLP, sizes [2E+L, 1024, 1024, 1024, 1], E the embedding size, L = 768 from a DistilBERT sentence encoder; 3 negatives from other videos; extra positive pairs (I_0, I_g), (I_0, I_j), (I_0, I_k) with matching negatives (source: App. A.2-A.3, p. 14).
- Frames are resized and cropped to 224x224 (source: App. A.1, p. 14).
- Downstream BC: MLP hidden sizes [256, 256] after BatchNorm, lr 1e-3, batch 32, 20,000 steps, evaluated every 1,000 steps and the best success rate reported (source: App. B.5, pp. 16-17, Sec. 4.1, p. 5). Reporting the best checkpoint of 20 evaluations favours all methods equally but is an optimistic protocol (source: assumption).
- Horizons: Franka 50 steps, MetaWorld 500, Adroit Pen 100 and Relocate 200 (source: App. B.1, p. 15). Demonstrations in simulation come from an RL state agent (Kitchen, Adroit) or a scripted policy (MetaWorld), real-robot ones from PlayStation-controller teleoperation (source: App. B.3, p. 16).
- Scratch baseline: ResNet50 with random weights and BC gradients passing into the encoder, with no augmentation stated (source: App. B.4, p. 16).
- Code and models: https://github.com/facebookresearch/r3m (source: App. A.4, p. 14).
- Seed counts for the real-robot runs are not stated (source: assumption: one run per task, 10 trials).

## Limitations / open questions

- Imitation learning only, with few demonstrations; RL might need a different representation (Sec. 5, p. 8).
- Single-frame representation; reward learning and task specification from human video and language are future work (Sec. 5, p. 8).
- Numbers for MoCo (345) are not comparable to PVR's own because of different proprioception and frame stacking (Sec. 4.1, p. 6).
- Open question: [[hansen2023pretraining]] reports that a scratch encoder with random-shift augmentation rivals frozen R3M; the scratch baseline here has no stated augmentation.
- Open question: the Adroit L1 result (removing L1 helps slightly) is not explained beyond a suspicion (Sec. 4.4, p. 7).

## Related

- related [[parisi2022pvr]]: its evaluation protocol is borrowed; MoCo (345) is PVR's best model, used here as a baseline.
- related [[hansen2023pretraining]]: re-tests frozen R3M against a stronger scratch baseline and finds it competitive with scratch plus augmentation; R3M fine-tuned with augmentation did best on Adroit.
- related [[srinivas2020curl]]: in-domain contrastive representation learning for control, the family R3M contrasts with.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
