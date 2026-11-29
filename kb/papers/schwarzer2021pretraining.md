---
id: schwarzer2021pretraining
title: Pretraining Representations for Data-Efficient Reinforcement Learning
authors: [Max Schwarzer, Nitarshan Rajkumar, Michael Noukhovitch, Ankesh Anand, Laurent Charlin, Devon Hjelm, Philip Bachman, Aaron Courville]
year: 2021
venue: NeurIPS 2021 (arXiv v1 read, which says "Preprint. Under review")
url: https://arxiv.org/abs/2106.04799
arxiv: 2106.04799
doi:
pdf_sha256: ff540e27d521df4e854f4816af26d6e5622a99790317fbb050a54a6accd82024
tags: [reinforcement-learning, pretraining, representation-learning, atari, data-efficiency, self-supervised, fine-tuning, sgi]
area: representation-learning
area2:
status: read
read: 2026-11-28
---

# Pretraining Representations for Data-Efficient Reinforcement Learning

## TL;DR

SGI pretrains an Atari encoder offline with three summed latent objectives (SPR, goal-conditioned RL,
inverse dynamics), then fine-tunes at a 100x lower encoder learning rate; large-ResNet SGI reaches 0.753
median HNS on Atari 100k. Pretraining on other games' frames mostly hurt.

## Problem

Deep RL from scratch is sample-inefficient and overfits (Sec. 1, p. 1). Exploration-based
pretraining needs months of interaction (APT 250M steps, CPT 4B) and ATC's offline pretraining needs
expert data; the paper wants offline representation pretraining that works on small data of arbitrary
quality and then helps Atari 100k (Sec. 1, p. 1, Sec. 4, p. 5).

## Method

- Shared convolutional encoder f_o gives z_t; three losses on its latents are summed during
  pretraining, with a target encoder f_m as an EMA of the online one, tau = 0.99 (Sec. 2, pp. 2-3,
  Fig. 1, p. 2, App. C.1, p. 16).
- SPR: a conv transition model h rolls latents forward K steps and a cosine-similarity loss to the
  target encoder's projections is minimised (Eq. 1, p. 3). Inverse dynamics: a 2-layer MLP predicts a_{t+k} from consecutive
  predicted/target latents (Sec. 2.3, pp. 3-4). Goal-conditioned RL: goals are target-encoder latents of a
  state up to 50 steps ahead, mixed with Gaussian noise (alpha ~ U(0, 0.5)) and permuted across the
  batch with probability 0.2; reward is d(z_t, g) - d(z_{t+1}, g) with d an exponentiated cosine
  similarity; a Rainbow-style Q head is conditioned on g through FiLM (Eq. 3-5, App. C.2, pp. 16-17; Alg. 1, p. 18).
- Fine-tuning: only the RL loss (Rainbow) and the SPR forward-dynamics loss remain; the
  pretrained encoder and dynamics model get a learning rate 100x lower, other pretrained weights 3x
  lower (Sec. 4.3, p. 6, App. C.1, p. 16).
- Pretraining data (Sec. 4.2, pp. 5-6): Random (6M transitions/game, random action repeats), Exploratory
  (first 6M steps of an inverse-dynamics curiosity agent), Weak (first 1M steps of each of 5 DQN Replay runs,
  5M total), Mixed (checkpoints spread over DQN training, 3M or 6M).
- Evaluation: Atari 100k (26 games, 100k agent steps), human-normalised score over 100 evaluation
  episodes and 10 seeds, with IQM and bootstrap CIs in App. B (Sec. 4.1, p. 5).
- Encoders: the 3-layer Mnih CNN ("S"), a ResNet ("M", 3 groups of 3 blocks, 32/64/64 channels) and a larger one
  ("L", 5 blocks per group, 48/96/96 channels, expansion 4, about 5x parameters) (App. C.3, p. 17).

## Assumptions

- A1: The benchmark is Atari 100k: 26 games, discrete actions, 100k agent steps (400k frames), sticky actions disabled (Sec. 4.1, p. 5).
- A2: Pretraining data is reward-free and comes from the same game that is later fine-tuned, 3M-6M transitions per game (Sec. 4.2, pp. 5-6).
- A3: Every pretraining run trains one encoder per game and configuration; the 10 seeds vary only fine-tuning, exploration and data order (App. C.1, p. 16).
- A4: Encoders are CNN/ResNets on 84x84 frames; DrQ-style random-shift and intensity augmentation is used in pretraining and fine-tuning (App. C.3-C.4, p. 17).
- A5: Fine-tuning keeps the SPR objective and Rainbow's hyperparameters from SPR (Sec. 4.3, p. 6, App. C.1, p. 16).
- A6: The cross-game test pretrains on 750k frames per clique game and fine-tunes on one game, in 5 hand-chosen cliques of similar games (App. F, p. 22).
- A7: Weak and Mixed data come from DQN Replay agents trained for the 50M-step runs (Sec. 4.2, pp. 5-6).

## Claims

- C1: SGI-M/L reaches median HNS 0.753 (IQM 0.745, mean 1.598) on Atari 100k, above SGI-None (0.343), SPR (0.415) and all compared methods except CPT (0.809, which uses 4B pretraining steps and no fine-tuning); SGI-M reaches 0.679 [A1, A2, A3, A4, A5] (Table 2, p. 7, Table 6, p. 16).
- C2: SGI-M beats ATC-M on the same Mixed data: median 0.679 vs 0.204 (IQM 0.567 vs 0.235), and ATC-M is not significantly different from SGI-None (p >> 0.05) [A1, A2, A4, A5] (Table 2, p. 7, Table 6, p. 16, App. B, p. 14).
- C3: Data quality matters, the benefit growing with task-relevant data: SGI-R median 0.326 vs 0.343 for SGI-None but 16 of 26 games better and 57% higher mean; SGI-E 0.456, SGI-W 0.589, SGI-M 0.679; average clipped return of the pretraining data correlates with fine-tuned score (p < 0.0001) with diminishing returns [A1, A2, A7] (Sec. 5.1, p. 7, Fig. 2, p. 7, Table 2, p. 7).
- C4: Expert data is not required: SGI-W, from weak DQN data, beats SGI-None by 72% in median HNS, and behavioural cloning on the Mixed data after fine-tuning (BC-M 0.548) is below SGI-M (0.679) and above ATC-M; BC-M@0 without fine-tuning scores 0.139 [A1, A2, A7] (Sec. 5, p. 7, Table 2, p. 7).
- C5: Pretraining unlocks larger networks: SGI-M/S (3-layer CNN, Mixed 3M) gives only minor benefit (IQM 0.444 vs about 0.38 without pretraining, the latter read off Fig. 3), while without pretraining the medium and large ResNets score lower than the small CNN (IQM about 0.24 and 0.11); with 3M Mixed frames the three reach about 0.45, 0.57 and 0.60, and the large one with 6M reaches 0.745 [A1, A2, A4] (Sec. 5.2, p. 8, Fig. 3, p. 8, Table 6, p. 16).
- C6: Combining objectives helps: median HNS for None 0.343, S 0.009, G 0.060, I 0.411, S+G 0.029, G+I 0.512, S+I 0.629, SGI 0.679; I is critical and S and G alone or together fall below no pretraining; the difference between SGI-M and G+I or S+I is not significant at p < 0.05 (p about 0.1) [A1, A2, A5] (Sec. 5.3, p. 8, Table 3, p. 8, App. B, p. 14).
- C7: Objectives that omit inverse dynamics show representational collapse (S, G, S+G; the pretrained encoder's states have high cosine similarity over training, Fig. 4), and adding SPR consistently pulls representations towards collapse, yet SGI outperforms the more diverse ATC, G+I and I representations in fine-tuning, so diversity does not by itself predict performance [A1, A2] (Sec. 5.3, pp. 8-9, Fig. 4, p. 8).
- C8: Naively fine-tuning ruins pretrained representations: median HNS for no pretraining 0.343, naive 0.429, frozen encoder 0.499, reduced learning rates 0.679 (mean 0.565, 0.845, 0.971, 1.149); the authors hypothesise early-fine-tuning gradients disrupt the representation, as in catastrophic forgetting [A1, A2, A5] (Sec. 5.4, p. 9, Table 4, p. 9, Table 6, p. 16).
- C9: During fine-tuning the SPR loss matters: removing it from SGI-M lowers median HNS 0.679 to 0.452 in Table 5 but 0.419 in Table 6 (the paper is inconsistent between the two; the text's roughly 33% fits 0.452), IQM 0.567 to 0.448, harming 19 of 26 games, and without pretraining DQN-only fine-tuning gets 0.161 against 0.343 with SPR; keeping all three SSL losses in fine-tuning gives 0.397, not better than SPR alone (gap significant only in median) [A1, A5] (Sec. 5.5, p. 9, Table 5, p. 9, Table 6, p. 16, App. B, p. 14).
- C10: Pretraining on other games' frames mostly does not help fine-tuning: with 750k frames per clique game (3M for a clique of 4) vs 750k from the target game alone, most games drop (e.g. Crazy Climber 52036 to 21830, Ms Pacman 1596 to 1352), Kangaroo improves (489 to 994) and Kung Fu Master is flat; the authors suspect Atari is a poor domain for transferable representations [A1, A3, A6] (App. F, p. 22, Table 10-11, p. 22).
- C11: SGI is competitive with exploration-based pretraining that needs far more data: SGI uses at most 6M transitions (about 4.5 days of experience) against 250M steps for APT/VISR and 4B for CPT; APT's median is 0.475 and VISR's 0.095 against SGI-E's 0.456 [A1, A2] (Sec. 5, p. 7, Table 2, p. 7).

## Implementation notes

- Loss weights: lambda_SPR = 2, lambda_IM = 1 in pretraining; batch size 256; EMA tau = 0.99 for both SPR and goal-RL target networks (source: App. C.1, p. 16).
- Pretraining length: a number of gradient steps equal to 10 epochs over 6M samples, however much data is used; one encoder per game and configuration; pretraining took 1-3 days on V100/P100, fine-tuning 4-12 h per run (source: App. C.1, p. 16).
- Fine-tuning learning rates: encoder and dynamics model x0.01 (a factor of 100 lower), other pretrained weights x1/3; the rest as in SPR including batch size, replay ratio, target update period and lambda_SPR (source: App. C.1, p. 16).
- Goal sampling: g from target representations of a state up to 50 steps ahead, noise alpha ~ U(0, 0.5), 20% of goals swapped within the batch; goal Q uses FiLM after the first layer of the MLP head, generator conv net 2 x 128 channels on the goal viewed as a 64x7x7 map (source: App. C.2, pp. 16-17).
- Q head has 512 hidden units (256 in SPR); encoder output is 64x7x7 for M and 96x7x7 for L (3,136 or 4,704 dims) (source: App. C.3, p. 17, Sec. 2.2, p. 3).
- ATC baseline: the authors re-implemented ATC with the SGI encoder, optimiser, data, augmentation and epochs, keeping ATC's batch structure of 32 subsequences of 8 steps; the projection head transfers to the first layer of the DQN head (source: App. C.5, pp. 17-18).
- Code: https://github.com/mila-iqia/SGI (source: abstract, p. 1; not checked).
- Augmentation: random crops (4-pixel padding, 84x84) plus intensity jitter, in pretraining and fine-tuning, as in SPR/DrQ (source: App. C.4, p. 17).

## Limitations / open questions

- A single encoder is pretrained per game and configuration, so pretraining variance is not measured (App. C.1, p. 16).
- Cross-game transfer is negative or neutral in most cliques; the authors suggest Atari may not suit transferable representations (App. F, p. 22).
- How representational collapse relates to performance is left for future work (Sec. 5.3, p. 9).
- The Mixed data is lower quality than the expert data used by ATC, but comes from the same DQN family, not from an unsupervised method such as CPT, whose data is not public (Sec. 4.2, p. 5).
- Open question (reader's): the learning-rate reduction is a constant factor from step 0 (the paper does not describe a schedule); nothing says whether warm-up or a staged unfreeze would do better than 0.01x from the start. Only Naive, Frozen and Reduced-LR arms are compared (Table 4, p. 9).
- Open question (reader's): the 100x lower rate also applies to the dynamics model, and no arm separates the encoder from the dynamics model.

## Related

- related [[srinivas2020curl]]: CURL's contrastive auxiliary loss is the other way to add an auxiliary representation loss to RL; SGI keeps SPR's latent prediction during fine-tuning (Sec. 5.5, p. 9).
- related [[farebrother2020generalization]]: whole-network fine-tuning vs frozen layers on Atari; here frozen beats naive but is below the reduced-lr schedule.
- related [[lee2022multigame]]: another pretrain-then-fine-tune Atari result; this paper's cross-game App. F is a smaller, negative one.
- related [[kumar2022finetuning]]: LP-FT is a head-first alternative to the paper's reduced learning rate for the same distortion concern.
- related [[yoon2023investigation]]: end-to-end vs pretrained encoder question on synthetic object tasks.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
