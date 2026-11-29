---
id: hansen2023pretraining
title: "On Pre-Training for Visuo-Motor Control: Revisiting a Learning-from-Scratch Baseline"
authors: [Nicklas Hansen, Zhecheng Yuan, Yanjie Ze, Tongzhou Mu, Aravind Rajeswaran, Hao Su, Huazhe Xu, Xiaolong Wang]
year: 2023
venue: ICML 2023 (arXiv v2 read)
url: https://arxiv.org/abs/2212.05749
arxiv: 2212.05749
doi:
pdf_sha256: f507cd09272ebae41907c010cfbfe2b67da03767241f1ba954edc4b9bd4bea13
tags: [pretraining, visual-representation, control, learning-from-scratch, data-augmentation, behavior-cloning]
area: representation-learning
area2:
status: read
read: 2026-11-28
---

# On Pre-Training for Visuo-Motor Control: Revisiting a Learning-from-Scratch Baseline

## TL;DR

A shallow ConvNet with random-shift augmentation (LfS +aug) is competitive with, sometimes better
than, frozen PVR, MVP and R3M across BC, PPO and DrQ-v2 on 17 tasks (sim and real robot). Frozen
features are marginally better at 10 demonstrations and much cheaper to train.

## Problem

Frozen visual representations pretrained on ImageNet or human video (PVR, MVP, R3M) were reported to help
control, but were compared to weak scratch baselines without augmentation (Sec. 1, p. 1). The paper builds strong
LfS baselines in the three papers' own setups, and asks when pretraining actually helps.

## Method

- Compared: PVR (MoCo-v2 ResNet50, ImageNet, multi-layer fusion, BC), MVP (MAE ViT-S 22M, 700K-frame HOI data,
  PPO), R3M (ResNet50, Ego4D, time-contrastive + language + L1, BC); all kept frozen as originally proposed
  (Table 1, Sec. 2, pp. 2-3).
- LfS (no aug) is a 4-6 layer ConvNet with ReLU; LfS (+aug) adds random shift augmentation (Sec. 2, p. 3).
- Setups copied from the original papers with no hyperparameter changes (Sec. 3, p. 4). BC: Adroit (2 tasks) and
  DMControl (5 tasks) with the PVR demonstrations (100 per task, 256x256 images centre-cropped to 224x224);
  on-policy RL: 8 PixMC tasks with PPO; off-policy RL: DrQ-v2 on the DMControl tasks (84x84 images, upsampled to
  224x224 for pretrained encoders); real robot: reach and pick on an xArm with 10 and 20 demonstrations (Sec. 3, p. 4).
- Further experiments: visual robustness on the DMControl Generalization Benchmark (random colours, video
  backgrounds) (Fig. 5, Fig. 6, p. 5-6), fine-tuning on Adroit (Table 5, p. 7), data efficiency with 10, 25, 100
  demonstrations (Fig. 8, p. 7), and wall-time (Table 4, p. 7).
- Appendix B gives the encoders: BC encoder is five 3x3 stride-2 conv layers with 32 channels and BatchNorm, then a
  3-hidden-layer MLP of width 256; per-frame features fused with Flare; random shift padding 12 (BC), 10 (PPO)
  (App. B.1-B.2, pp. 13-15).

## Assumptions

- A1: Pretrained representations are used frozen unless the experiment says fine-tuned, following the original
  formulations (Sec. 2, p. 2).
- A2: Downstream tasks are visually simple, mostly simulated robot-control tasks with a fixed or near-fixed domain (Sec. 5, p. 8).
- A3: Pretraining data is out-of-domain real-world images or human video (ImageNet, Ego4D, HOI) and downstream data is
  simulated or a lab robot, so there is a domain gap (Sec. 5, p. 8).
- A4: The comparison uses each original paper's setup and hyperparameters; LfS and pretrained arms differ only in the
  visual encoder and augmentation (Sec. 3, p. 4).
- A5: The BC results use 100 demonstrations per task unless the data-efficiency study varies it (Sec. 3, p. 4, Fig. 8, p. 7).
- A6: Small-scale statistics: 5 seeds in simulation, 2 seeds and 20 trials per task on the real robot (Fig. 1, p. 2, Sec. 3, p. 4).

## Claims

- C1: In BC, LfS (+aug) is competitive with the best of frozen PVR/MVP/R3M: for example Adroit Pen 74.8 vs 81.3, Relocate 51.4 vs 47.5, Walker Stand 875.5 vs 818.2, Walker Walk 791.6 vs 788.0 (return), real-robot Pick 55.0 vs 35.0 and Reach 85.0 vs 90.0; plain LfS (no aug) is much worse (Pen 22.0) [A1, A2, A3, A4, A5, A6] (Table 2, p. 4).
- C2: In PixMC PPO, LfS (+aug) and LfS are comparable to the pretrained encoders on most of the 8 tasks and no pretrained representation is best everywhere; MVP outperforms the other pretrained representations on PixMC, its own benchmark, on average but is comparatively worse on Adroit and DMControl. Augmentation is not needed for PPO there [A1, A2, A4, A6] (Fig. 4, Sec. 4, p. 5, App. B.2, p. 15).
- C3: In DrQ-v2 on DMControl, LfS (+aug) is clearly better than the frozen pretrained representations [A1, A2, A4, A6] (Fig. 1, p. 2).
- C4: Frozen pretrained encoders are fragile to visual shift: LfS with strong augmentation (shift plus colour jitter) far outperforms them under random colours (BC 53 vs 37 best pretrained) and video backgrounds (BC 33 vs 9); MVP and R3M, pretrained without colour jitter, are no more robust than plain LfS [A1, A4, A6] (Fig. 6, Sec. 4, p. 6).
- C5: Policy-time colour jitter on frozen pretrained features gives small gains at most, and the authors call applying strong augmentation with a frozen representation ineffective: on random colours (off-policy RL) PVR goes 49 to 61 with jitter, MVP 4 to 10 and R3M 4 to 5; on video backgrounds PVR 8 to 12, MVP 5 to 7 and R3M 4 to 6; all stay far below LfS with shift plus jitter (80 and 44) [A1, A4, A6] (Fig. 7, p. 6).
- C6: Fine-tuning on Adroit BC with task data: it improves PVR (52.9 to 65.0) and R3M (64.0 to 80.5, above LfS +aug's 63.1) but only together with random shift augmentation; fine-tuning without augmentation lowers success (PVR 50.5, R3M 55.5), and MVP (ViT) gets worse in both cases (18.7, 31.1) [A4, A6] (Table 5, p. 7).
- C7: With 100 demonstrations LfS (+aug) is best on DMControl BC; at 10 demonstrations frozen PVR and R3M are marginally better, MVP is not (plot values, not tabulated: PVR and R3M about 26-27, LfS +aug about 26, MVP about 21, LfS about 11); averaged over DMControl tasks and 3 seeds (not the 5 of A6); performance drops fast with fewer demonstrations for every method [A1, A2, A5, A6] (Fig. 8, p. 7).
- C8: Frozen features cut BC training wall-time by at least an order of magnitude (0.003 vs 0.263 s/iteration on Adroit, 0.006 vs 0.270 on DMControl) because features are cached, but inference is slower (2.66 vs 1.61 s/episode Adroit, 11.00 vs 3.81 DMControl); in RL training the times are similar (DrQ-v2 13.00 vs 10.20 s/1k frames, PPO 11.90 vs 19.40 s/iteration, pretrained faster for PPO) [A1, A4] (Table 4, p. 7).
- C9: The authors conjecture, not test, that the gap comes from benchmarks being too visually simple and from a domain gap ("real-to-sim") between out-of-domain pretraining data and in-domain data that in-domain fine-tuning removes; they recommend pretraining on closer data or fine-tuning with BC/RL [A2, A3] (Sec. 5, pp. 7-8).
- C10: ResNet-based representations (PVR, R3M) are easier to fine-tune than the ViT (MVP), which the authors attribute presumably to known ViT optimisation problems [A4] (Sec. 4, p. 6, Table 5, p. 7).
- C11: In BC on the DMControl Generalization Benchmark, LfS with shift plus colour jitter (53.1 random colours, 33.0 video background) or shift plus random overlay (39.3, 46.6) beats the best pretrained representation (37.2, 9.2); the choice of strong augmentation matters for robustness but either beats the best pretrained one [A1, A4, A6] (Table 3, p. 6).
- C12: In Adroit, LfS (+aug) benefits from the near view (70 vs 56 far) and R3M from the far view (61 near vs 68 far); PVR (51 vs 55) and MVP (42 vs 45) change by 3-4 points; plain LfS is better in the far view (11 near vs 28 far); mean over two tasks and 5 seeds [A1, A4, A6] (Fig. 10, p. 16).

## Implementation notes

- LfS encoder, policy head, augmentation padding and the 100 demonstrations: App. B (source: App. B.1-B.3, pp. 13-15); code at https://github.com/gemcollector/learning-from-scratch.
- The paper does not give the fine-tuning learning rate, number of epochs or unfreezing schedule for Table 5 in the main text; the fine-tune uses the task-centric BC objective (source: Sec. 4, p. 6); numbers were not found in the appendix pages read.
- Adroit results are averaged over two camera views (near and far): LfS (+aug) 70 and 56, R3M 61 and 68 (source: Fig. 10, p. 16).
- Fig. 8 values (data efficiency) are read off the plot, not stated in a table (source: Fig. 8, p. 7, values read off the plot).

## Limitations / open questions

- The authors say their comparison is about the then-current set of three representations and a newer MVP release exists; they expect conclusions unchanged (footnote, p. 3).
- Pretraining data and benchmarks differ in domain; conclusions "ultimately a conjecture" about the future of pretraining (Sec. 5, p. 8).
- Open question: all tasks have a single visually simple scene; whether a frozen encoder helps on a 2D game with a sprite style unlike the pretraining data is untested here.
- Open question: Table 5 compares fine-tuning with augmentation only on Adroit BC; no result for RL or other domains.

## Related

- contradicts [[parisi2022pvr]]: its [[parisi2022pvr#C1]] (frozen PVR clearly beats scratch) used an unaugmented scratch baseline ([[parisi2022pvr#A8]]); on PVR's Adroit and DMControl BC tasks a shallow augmented LfS is competitive (Habitat and Kitchen not tested).
- related [[nair2022r3m]]: its [[nair2022r3m#C2]] (scratch poor in the low-data regime) uses an unaugmented ResNet50 scratch ([[nair2022r3m#A8]]) on other benchmarks; on PVR's Adroit and DMControl tasks at 100 demonstrations augmented LfS is competitive with frozen R3M, while at 10 demonstrations frozen R3M is marginally better ([[hansen2023pretraining#C7]]), so R3M's low-data setup is untested here.
- related [[srinivas2020curl]]: auxiliary-loss scratch learning that this paper cites as a strong LfS family, with augmentation.
- related [[farebrother2020generalization]]: also finds fine-tuning or regularisation of the whole network decides generalisation in pixel RL.
- related [[yoon2023investigation]]: mixed: end-to-end CNNs are on par with pretrained slots on Object Interaction ([[yoon2023investigation#C2]]) but near 50% on the comparison tasks where pretrained slots match ground truth ([[yoon2023investigation#C3]]); synthetic object tasks, not control from images.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
