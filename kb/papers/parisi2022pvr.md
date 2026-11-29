---
id: parisi2022pvr
title: "The (Un)Surprising Effectiveness of Pre-Trained Vision Models for Control"
authors: [Simone Parisi, Aravind Rajeswaran, Senthil Purushwalkam, Abhinav Gupta]
year: 2022
venue: ICML 2022 (arXiv v2 read)
url: https://arxiv.org/abs/2203.03580
arxiv: 2203.03580
doi:
pdf_sha256: e46bf9d6f54f4d094fff13e519bd01383b4de9cae7bf2f5b046977591bcd1ee3
tags: [pretraining, visual-representation, control, frozen-features, behavior-cloning, moco, feature-hierarchy]
area: representation-learning
area2:
status: read
read: 2026-11-28
---

# The (Un)Surprising Effectiveness of Pre-Trained Vision Models for Control

## TL;DR

Freezes off-the-shelf vision models (ImageNet/Places; supervised, MoCo, CLIP) as the perception
module of BC policies in Habitat, DMC, Adroit and Kitchen. MoCo with crop-only augmentation and fused
conv layers 3-5 matches or beats ground-truth features and beats a non-augmented scratch policy.

## Problem

Control policies are mostly trained tabula rasa from in-domain frames, while vision models pretrained on large
datasets are not used for control (Sec. 1, p. 1). The paper asks whether one frozen model, pretrained only on
out-of-domain data, can serve different control tasks, and which pretraining choices matter.

## Method

- Paradigm: a vision model is pretrained once, frozen, and its output (the PVR) is the policy's state input; the policy
  is trained by behaviour cloning on expert trajectories (Fig. 2, p. 2, Sec. 3.3, p. 4).
- Domains: Habitat ImageNav (5 Replica scenes), DMC (5 tasks), Adroit (Relocate, Reorient-Pen), Franka Kitchen
  (5 tasks); baselines are ground-truth state, random frozen conv features, and the same conv net trained from scratch
  with the policy (Sec. 3.1-3.2, pp. 3-4).
- Models: ResNet-34/50 supervised (ImageNet), MoCo-v2 ResNet-50, CLIP RN50 and ViT-B/32 (Sec. 3.2, p. 4).
- MuJoCo policy: MLP over the last three frames' PVRs fused with Flare; Habitat: LSTM over concatenated current-view
  and goal-view embeddings (Fig. 5, p. 4).
- Studies: off-the-shelf models (Sec. 4.1, Fig. 6, p. 5), in-domain vs out-of-domain pretraining data (Sec. 4.2,
  Fig. 7, p. 6), MoCo augmentation ablation (Sec. 4.3, Fig. 8, p. 6), features from layers 3/4/5 (Sec. 4.4, Fig. 9, p. 7),
  full-hierarchy fusion (Sec. 4.5, Fig. 10, p. 7). Intermediate layers are compressed to the layer-5 size by two extra
  residual blocks fine-tuned on the pretraining task (App. A.4, p. 13).

## Assumptions

- A1: The vision model is frozen during policy learning; fine-tuning was not studied (Sec. 5, p. 7).
- A2: Policies are trained by behaviour cloning on expert demonstrations, not RL (Sec. 3.3, p. 4, Sec. 5, p. 8).
- A3: Small-data regime: 1,250-50,000 samples per MuJoCo task, 100 trajectories per task in Adroit and DMC, 25 in Kitchen, 2.1M in Habitat (App. A.1-A.2, p. 12).
- A4: The ground-truth feature baseline is the environments' default state vector, which is not necessarily an ideal representation (footnote 2, p. 7).
- A5: Pretraining is image-level (single frames, no temporal or action data) (Sec. 3.2, p. 4).
- A6: Results are means over 5 seeds in simulated environments only (Fig. 6, p. 5, Sec. 3.1, p. 3).
- A7: Visual inputs are 64x64 (Habitat) or 256x256 (MuJoCo) RGB images; no proprioception in MuJoCo (App. A.1-A.2, p. 12).
- A8: The from-scratch baseline is trained without data augmentation (reader's inference, Sec. 3.2, p. 4, App. A.2, p. 12).
- A9: The MuJoCo in-domain pretraining sets are small, 25k-250k frames from the expert policies, against 1.2M for ImageNet (App. A.3, p. 12).

## Claims

- C1: Any off-the-shelf frozen PVR is clearly better than training the perception module from scratch together with the policy (Habitat 69, Adroit 52, DMC 42, Kitchen 30 for scratch; random frozen features worse than most PVRs) [A1, A2, A3, A6, A7, A8] (Fig. 6, Sec. 4.1, p. 5).
- C2: No off-the-shelf PVR is clearly superior across all four domains; SSL (MoCo) is better on average than supervised models (RN50, CLIP); MoCo matches ground truth in Habitat (87 vs 86) but no off-the-shelf PVR matches ground truth in MuJoCo (for example Adroit 73 vs 92, DMC 70 vs 80) [A1, A2, A3, A6] (Fig. 6, Sec. 4.1, p. 5).
- C3: Pretraining MoCo on in-domain frames (Habitat, DMC, Adroit, Kitchen images) does not help much: on Habitat it gives 90 vs 87 (ImageNet) and 89 (Places), and on MuJoCo domains it is no better or worse (DMC 59 vs 70 ImageNet, Adroit 71 vs 73, Kitchen 62 vs 65); the authors conclude the key to representations that work across control domains does not lie only in the training dataset, and say larger or more diverse in-domain sets may bridge the gap [A1, A2, A3, A5, A6, A9] (Fig. 7, Sec. 4.2, p. 6).
- C4: Augmentations matter differently for control than for recognition: MoCo with crop-only augmentation is as good as or better than all-augmentations, and colour-only is worse everywhere except DMC (Habitat 90 crop / 87 all / 76 colour; Kitchen 65 / 65 / 52); the authors read this as translation and occlusion invariance being more useful than colour invariance [A1, A2, A3, A5, A6] (Fig. 8, Sec. 4.3, p. 6).
- C5: Layer choice depends on the task: layer-5 (last) features are best in Habitat (up to 90-91) while earlier layers (3, 4) are better for fine-grained MuJoCo tasks (for example DMC, MoCo Aug+ layer 3: 78, layer 5: 70; Kitchen 77 vs 65) and layer-3 features can match ground truth [A1, A2, A3, A6] (Fig. 9, Sec. 4.4, p. 7).
- C6: Fusing layers 3, 4 and 5 of crop-only MoCo gives a single PVR competitive with or better than ground truth in all four domains, and better than ground truth in Kitchen; with ImageNet pretraining the 345 variant scores Habitat 88, Adroit 83, DMC 78, Kitchen 76 [A1, A2, A3, A4, A6] (Fig. 10, Sec. 4.5, p. 7, Fig. 1, p. 1).
- C7: The paper's headline is that frozen PVRs pretrained only on out-of-domain data (never seeing a frame of the evaluation environments) can be competitive with or better than ground-truth state features for imitation learning, in a data-limited regime [A1, A2, A3, A4, A6, A8] (p. 1, Sec. 1, p. 2, Sec. 5, p. 8).
- C8: The authors present freezing as a probe-style protocol (like linear probing) and leave full fine-tuning for future work; RL is left for future work because evaluating many models with RL was too expensive [A1, A2] (Sec. 5, pp. 7-8)

## Implementation notes

- Habitat policy uses BatchNorm then a 2-layer MLP, a 2-layer LSTM then a 1-layer MLP, hidden size 1,024; RMSprop lr 1e-4, mini-batches of 16 x 100 consecutive steps, 125,000 updates, gradient clip 40 (source: App. A.1, p. 12).
- MuJoCo policy: BatchNorm then 3-layer MLP of 256 units with ReLU; Adam lr 1e-3, mini-batches of 256, 100 epochs; evaluation on 100 online trajectories every two epochs, best three epochs averaged (source: App. A.2, p. 12).
- Data: Habitat 10,000 shortest-path trajectories per scene (~2.1M samples); Adroit 100 trajectories (10,000 / 20,000 samples); DMC 100 trajectories, action repeat 2, 50,000 samples per task; Kitchen 25 trajectories per task (6,250 total) (source: App. A.2, p. 12).
- Pretraining sets: ImageNet 1.2M, Places 1.8M images, Habitat ~2.4M, MuJoCo 30,000 Adroit, 250,000 DMC, 25,000 Kitchen images; pretraining one PVR took 1-3 days on 2 nodes of 4 GTX 1080 Ti, one policy 8-24 h (source: App. A.3, A.5, pp. 12-13).
- Fig. 1's "Our PVR" values (Habitat 88, Adroit 85, DMC 77, Kitchen 87) differ from Fig. 10's single entries; the paper does not say which variant Fig. 1 shows (source: assumption: crop-only MoCo, full hierarchy, unknown dataset).
- Whether the 5 seeds also cover pretraining is not stated (source: assumption: policy seeds only).

## Limitations / open questions

- Frozen models only, no fine-tuning and no RL (Sec. 5, p. 7).
- The in-domain pretraining data is small (collected from the expert policies) and larger or more diverse in-domain sets were not tried (Sec. 4.2, p. 5-6).
- Open question: ground-truth features are a weak oracle (footnote 2, p. 7), so "matches ground truth" is not an upper bound.
- Open question: the study has no visual-shift test, which [[hansen2023pretraining]] later shows matters, and no scratch baseline with augmentation.

## Related

- related [[hansen2023pretraining]]: re-runs the PVR setting with a scratch encoder plus random shift augmentation and finds it competitive with frozen PVR; also fine-tuning with augmentation.
- related [[srinivas2020curl]]: cited as prior work showing crop augmentation matters when learning representations for control.
- related [[reed2022generalist]]: pretraining vs scratch on held-out tasks in a generalist agent; different setting (sequence model, Atari).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
