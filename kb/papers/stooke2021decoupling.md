---
id: stooke2021decoupling
title: Decoupling Representation Learning from Reinforcement Learning
authors: [Adam Stooke, Kimin Lee, Pieter Abbeel, Michael Laskin]
year: 2021
venue: ICML 2021 (PMLR 139; arXiv v3 read)
url: https://arxiv.org/abs/2009.08319
arxiv: 2009.08319
doi:
pdf_sha256: c513dc777ee352b08e19aaad9b7b6ffc13ec121a368d33901a398ff4eb14e808
tags: [reinforcement-learning, representation-learning, contrastive-learning, atari, dmcontrol, dmlab, frozen-encoder, pretraining, multi-task]
area: representation-learning
area2:
status: read
read: 2026-11-28
---

# Decoupling Representation Learning from Reinforcement Learning

## TL;DR

Augmented Temporal Contrast (ATC), an InfoNCE task over near-future observations with random shift, trains
a CNN encoder with no reward and no RL gradient. Online it matches end-to-end RL in DMControl, DMLab and
5 of 8 Atari games; pretrained on demonstrations and frozen it beats the other tested UL methods.

## Problem

End-to-end RL learns visual features only through the reward, which makes sparse-reward tasks hard and
ties the features to one task; prior attempts to detach the encoder from RL lost performance (Sec. 1,
p. 1, Sec. 2, p. 2). The paper wants an unsupervised task good enough that the encoder needs no RL
gradient, online or as a frozen pretrained module.

## Method

- ATC: anchor o_t and positive o_{t+k} from the same trajectory, both randomly shifted; encoder f_theta
  and linear compressor g_phi give a code c_t, a residual MLP predictor h_psi gives p_t = h(c_t) + c_t; the
  positive is encoded by a momentum copy of the encoder and compressor (EMA coefficient tau, Eq. 1); loss is
  InfoNCE with a bilinear logit p_i W c_j+ and all other positives in the batch as negatives (Eq. 2, Sec. 3,
  p. 3, Fig. 1, p. 3). No rewards or actions are used.
- Online decoupled RL: the policy reads the latent image from the encoder with the gradient stopped; the
  encoder trains only by ATC on a small replay buffer of recent observations (Alg. 1, p. 11, Sec. 4.2, p. 4).
- Benchmark protocol for encoder pretraining: collect expert demonstrations, pretrain the encoder offline
  with each UL algorithm, then train RL with the encoder frozen (Sec. 4.3, p. 4).
- Environments and RL: DMControl with RAD-SAC (six environments online); Atari with PPO (8 games, sticky
  actions); DMLab with PPO and an LSTM (Explore Goal Locations and Lasertag, small and large) (Sec. 4.1,
  pp. 3-4). The encoder strides are (2,2,2,1) instead of (2,1,1,1), cutting the 84x84 conv output from 35x35
  to 7x7 (footnote 1, p. 4).
- Subpixel random shift: new pixels are linear interpolations of the four nearest pixels at a random
  displacement, used to augment the compressed latent images (Sec. 4.5, p. 7).

## Assumptions

- A1: The encoder's input is pixels, with random-shift augmentation applied to ATC's observations (84x84 for DMControl and Atari, 72x96 for DMLab) (Sec. 3, p. 3, Table 1-3, pp. 13-14).
- A2: For the offline benchmark, pretraining data are demonstrations from partially trained RL agents of the same environment: 125k Atari samples from DQN replay (scores in Table 8), 50k RAD-SAC transitions in DMControl, 125k samples from partially trained agents in DMLab (average returns 127 in Explore Small and 6 in Lasertag Small) (Sec. 4.3, p. 4, App. A.5, p. 16).
- A3: The downstream policy trains with a frozen encoder in the offline benchmark and still needs observation augmentation (random shift) on the encoder's input or latent image (Sec. 4.5, pp. 6-7).
- A4: The Atari games are a subset of eight: Alien, Breakout, Frostbite, Gravitar, Pong, Qbert, Seaquest, Space Invaders; the multi-task encoder uses all eight (Fig. 4, p. 6, Table 8, p. 16).
- A5: Results are learning curves with 3-10 seeds, not tables; comparisons are visual (Fig. 2-8, pp. 5-7).
- A6: Baseline UL algorithms (VAE-T, CPC, Pixel Control, ST-DIM, inverse) were tuned by coarse sweeps, and the shown setting was best (App. A.5, p. 16).
- A7: ATC's temporal shift k is 1 in DMControl and 3 in DMLab and Atari (Table 5-7, p. 15).

## Claims

- C1: In DMControl online, an encoder trained only by ATC (no RL gradient) matches or exceeds end-to-end RL in all six environments, and clearly helps in Cartpole-Swingup-Sparse; Cheetah-Run needed twice the ATC update rate [A1, A4, A5] (Sec. 4.2, p. 4, Fig. 2, p. 5).
- C2: In DMLab online, detached ATC matches or beats end-to-end RL in Lasertag, but in Explore uniform ATC is slightly below RL and only prioritised ATC is above it; in the large Lasertag the RL-only agent stays at zero average score while ATC learns; prioritised ATC replay (Explore) and 2x ATC updates (Lasertag) close the remaining gap to RL+ATC [A1, A5] (Sec. 4.2, p. 4, Fig. 3, p. 5).
- C3: In Atari online, detached ATC works as well as end-to-end RL in 5 of 8 games, with the weakest results in Breakout and Space Invaders; using ATC as an auxiliary loss or to initialise weights helps 6 of 8 games, and Space Invaders benefits from weight initialisation with an initial 100k transitions of uniform-random data [A1, A4, A5, A7] (Sec. 4.2, p. 4, Fig. 4, p. 6).
- C4: With the encoder pretrained offline on demonstrations and frozen, ATC matches or outperforms the other UL algorithms in all domains tested (VAE-T, CURL's contrast, CPC, Pixel Control, ST-DIM, inverse); in DMControl it alone matches or beats the end-to-end reference in all four test environments [A1, A2, A3, A5, A6] (Sec. 4.3, p. 5, Fig. 5-7, pp. 6-7).
- C5: In Atari with frozen pretrained encoders, ATC is the only UL algorithm to match the end-to-end reference in Gravitar and Breakout, performs best of the UL algorithms in Space Invaders, and exceeds the end-to-end reference in 3 of the 4 games shown (caption), but stays well below end-to-end RL in Space Invaders (about 950 vs 1400 at 25M agent steps, read off Fig. 7) [A2, A3, A4, A5, A6] (Sec. 4.3, p. 5, Fig. 7, p. 7).
- C6: A single ATC encoder pretrained on four DMControl environments, frozen, supports efficient RL on held-out environments (Hopper, Pendulum, Finger, and the sparse Cartpole), with Pendulum-Swingup and Cartpole-Swingup-Sparse standing out as benefiting from the transfer; the pretraining needed only 20,000 encoder updates [A1, A2, A3, A5] (Sec. 4.4, p. 5, Fig. 8, p. 7).
- C7: Multi-task ATC in Atari is mixed: one encoder pretrained on all eight games lowers performance relative to single-game pretraining in 3 of 8 games, partly recovered by doubling the filters per layer; an encoder trained on seven games and tested on the held-out eighth loses most of the performance in most games while still beating a frozen random encoder, which the authors read as limited transfer of visual features across games [A2, A3, A4, A5] (Sec. 4.4, pp. 5-6, Fig. 13, p. 12).
- C8: In offline pretraining, random shift helped in all domains; in Atari it hurt Gravitar when applied to every observation, and reducing its probability to 0.1 removed the harm while keeping the benefit in other games (used in the main Atari runs) [A1, A2, A3, A5] (Sec. 4.5, p. 6, Fig. 9, p. 8, Table 6, p. 15).
- C9: In DMControl, RL needs augmentation even with a frozen pretrained encoder (random shift on the policy's input worked best), and pixel-level shifts on the latent image are too large: subpixel random shift with maximum displacement 0.5 restores the performance of raw-image augmentation and lets RL replay compressed latent images without running the encoder during policy training [A3, A5] (Sec. 4.5, pp. 6-7, Fig. 10, p. 8).
- C10: In Breakout alone, forming ATC batches from trajectory segments (contrasting each anchor against neighbouring time steps as hard negatives) gives a significant benefit; it had no effect in other Atari games, and equal or better results came from individual transitions in DMControl and DMLab; a similarity (BYOL-style) loss does not capture the benefit [A4, A5] (Sec. 4.5, p. 7, Fig. 11, p. 8).
- C11: Encoder analysis in Breakout: a low-performing UL encoder attends to the paddle, whereas the full ATC encoder (random shift plus sequence data) attends near the ball, as the end-to-end RL encoder does; RL-trained encoders in appendix examples also attend to score areas [A4] (Sec. 4.5, p. 7, Fig. 12, p. 8, Fig. 14-15, p. 12).
- C12: ATC's offline accuracy at identifying the positive among hundreds of negatives was often above 90% at convergence, but the authors did not observe a strong correlation between this accuracy and downstream RL performance relative to end-to-end training; random shift often lowered the accuracy while improving RL [A1, A2, A5] (Sec. 4.5, pp. 7-8).
- C13: In a few Atari games, including the RL loss in encoder training still surpasses UL-only ATC; early attempts to feed actions to the predictor or to add an inverse loss gave no strong gain, and multi-task training needed no reward-balancing technique [A4, A5] (Sec. 5, p. 8).

## Implementation notes

- ATC common settings: learning rate 1e-3 with cosine annealing, momentum target tau 0.01 updated every step, predictor hidden size 512, replay buffer 1e5 observations, random shift pad 4 (source: Table 4, p. 15).
- DMControl ATC: shift probability 1, k = 1, batch as RL (individual observations), UL updates as many as RL updates (2x in Cheetah), minimum 1e4 agent steps before UL and RL, latent size 128 (source: Table 5, p. 15). Encoder: 4 conv layers, 32 filters, strides [2,2,2,1], RL latent dim 50 (source: Table 1, p. 13).
- Atari ATC: shift probability 0.1, batch 512 (32 trajectories of 16 steps), k = 3, minimum 5e4 agent steps to start UL and 1e5 to start RL, latent size 256; UL updates annealed quadratically from 6 per sampler iteration, plus 1e4 updates once at 1e5 steps for weight initialisation (source: Table 6, p. 15, Sec. 4.2, p. 4).
- DMLab ATC: shift probability 1, batch 512 single observations, k = 3, 2 UL updates per sampler iteration, latent 256 (source: Table 7, p. 15).
- Offline pretraining: DMControl ATC used 1-step temporal contrast, 5e4 updates, batch 256 on 5e4 RAD-SAC transitions; DMLab swept learning rates 3e-4 and 1e-3 and 5e4/1.5e5 updates, with the lower rate and more updates helping Lasertag, on 125k samples (source agents' average returns 127 in Explore Small, 6 in Lasertag Small); Atari used 125k samples from DQN agents trained for 15M steps with epsilon-greedy 0.1, final ATC results at 5e4 updates (1e5 tried) (source: App. A.5, p. 16).
- Atari PPO: Adam 2.5e-4 with linear annealing, 16 envs, 128-step sampling interval, 4 epochs, 4 minibatches, clip 0.1, GAE 0.95, reward clipping, sticky actions 0.25, no episodic lives (source: Table 2, p. 14).
- Subpixel shift: tested maximum displacements 0.1, 0.25, 0.5, 0.75, 1.0 pixel, 0.5 chosen; edge padding of 1 (source: Sec. 4.5, p. 7).
- Observation normalisation on the latent image made no difference to the RL agents in Atari (source: App. A.5, p. 16).
- Code: github.com/astooke/rlpyt, directory rlpyt/ul (source: abstract, p. 1; not checked).

## Limitations / open questions

- Atari multi-task and cross-game transfer is weak (C7); only a few games show UL-only ATC below RL+ATC (C13).
- ATC accuracy does not predict RL performance; understanding which features matter for control is left open (Sec. 4.5, p. 8).
- No theory of domain shift when the representation is learned online (Sec. 5, p. 8).
- Results are figures (3-10 seeds), with no table of final scores or tests; differences in C4/C5 are read off curves.
- Open question (reader's): in Fig. 8 the four-task encoder ends below end-to-end RL on Cheetah-Run (a training environment) and on held-out Finger Spin; the text does not discuss either.
- Open question (reader's): all pretraining data come from the target environment's own agent; the paper does not test random or low-quality data (the SGI paper does: [[schwarzer2021pretraining]]).

## Related

- extends [[srinivas2020curl]]: ATC keeps CURL's momentum encoder and random-shift augmentation and adds temporal contrast, a predictor, and a detached (no RL gradient) use.
- related [[schwarzer2021pretraining]]: SGI re-implements ATC on Atari 100k; its ATC-M is not significantly better than SGI-None there (Sec. 5, p. 7, App. B, p. 14).
- related [[farebrother2020generalization]]: Atari fine-tuning and frozen layers.
- related [[lee2022multigame]]: multi-game Atari pretraining; ATC's multi-game encoder shows a loss in 3 of 8 games.
- related [[kumar2022finetuning]]: fine-tuning vs probing a pretrained encoder; ATC studies only frozen, online-trained or auxiliary use, not fine-tuning a pretrained one.
- related [[liu2025prototypes]]: frozen encoder pretrained on several domains, transferred to unseen domains.
- related [[yoon2023investigation]]: end-to-end vs pretrained object encoders.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
