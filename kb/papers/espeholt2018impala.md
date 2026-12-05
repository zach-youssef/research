---
id: espeholt2018impala
title: "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures"
authors: [Lasse Espeholt, Hubert Soyer, Remi Munos, Karen Simonyan, Volodymyr Mnih, Tom Ward, Yotam Doron, Vlad Firoiu, Tim Harley, Iain Dunning, Shane Legg, Koray Kavukcuoglu]
year: 2018
venue: ICML 2018 (read as arXiv v3)
url: https://arxiv.org/abs/1802.01561
arxiv: 1802.01561
doi:
pdf_sha256: a6314455ae8d10055fcfd9848125807ed57449b97b25711eabfe4fa3e54dce0d
tags: [impala, v-trace, distributed-rl, actor-critic, convolutional-encoder, residual-network, multi-task, atari, dmlab]
area: rl-algorithms
area2: game-agents
status: read
read: 2026-12-05
---

# IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures

<!-- Read arXiv v3 (2018-06-28), 22 PDF pages: main text pp. 1-8, supplement pp. 11-22 (App. A-G).
References (pp. 9-10) skimmed; the proofs of App. A were read but not checked. arXiv licence:
non-exclusive distribution licence 1.0; this note paraphrases and copies no figures. Code not read. -->

## TL;DR

IMPALA decouples actors from a GPU learner and corrects policy lag with V-trace, reaching 250K
frames/s. A 15-conv residual encoder beats a shallow one on Atari-57 (median 191.8% vs 93.2%) and
DMLab-30 (46.5% vs 37.1%).

## Problem

Training one agent on many tasks needs throughput that A3C-style gradient-passing workers lack,
and batched synchronous methods stall on the slowest environment; decoupled acting makes the data
off-policy (Sec. 1-2, pp. 1-2).

## Method

- Actors run unrolls of n steps and send trajectories (with behaviour probabilities and initial
  LSTM state) to one or more learners; learners fold time into the batch dimension (Sec. 3, pp. 2-3).
- V-trace value target with truncated importance weights ρ = min(ρ̄, π/μ), c = min(c̄, π/μ);
  policy gradient uses ρ times (r + γ v_next - V); l2 value loss and entropy bonus (Eq. 1-4,
  Sec. 4, pp. 3-4). Experiments use ρ̄ = c̄ = 1 (Sec. 5.2.2, p. 6).
- **Shallow encoder** (Fig. 3 left, p. 5): input 96x72 RGB divided by 255; conv 8x8 stride 4, 16
  channels; conv 4x4 stride 2, 32; ReLU after each; FC 256; LSTM 256 (also fed previous reward and
  action) giving policy and value. 2 conv layers, 1.2M parameters.
- **Deep encoder** (Fig. 3 right, p. 5): three sections with 16, 32, 32 channels, each a 3x3
  stride-1 conv, 3x3 max-pool stride 2, then two residual blocks (ReLU, 3x3 conv, ReLU, 3x3 conv,
  add); ReLU, FC 256, LSTM 256. 15 conv layers, 1.6M parameters. The figure draws no normalisation
  layers and no upsampling path.
- Language tasks add a 20-d word embedding into an LSTM 64 (Fig. 3, p. 5).
- **Atari input and networks** (p. 7, App. G, pp. 21-22): 84x84 grayscale, action repeat 4,
  max-pool over the last 2 repeated frames, stack of 4, life loss ends the episode, rewards clipped
  to [-1, 1]; no LSTM. The Atari shallow net is described as equivalent to the feed-forward net of
  Mnih et al. 2016 (A3C), "which features three convolutional layers". Unroll 20, batch 32, γ 0.99,
  RMSProp (momentum 0, ε 0.01), lr 6e-4 annealed to 0, entropy 0.01, baseline scale 0.5, gradient
  norm clip 40.
- **DMLab** (App. D, pp. 17-18): 96x72, action repeat 4, unroll 100, 9 actions; 24-run sweeps over
  entropy cost, learning rate and RMSProp ε, or population based training (PBT, App. F, p. 20).

## Assumptions

- A1: Discrete action spaces with a policy over them, discounted infinite-horizon RL in an MDP (Sec. 4, p. 3, App. D, p. 17).
- A2: Actors record the behaviour policy's probabilities, and truncation levels satisfy ρ̄ ≥ c̄ (Sec. 3, p. 2, Sec. 4.1, p. 3).
- A3: Training uses very many environment frames (about 1e9 for DMLab single tasks, 1e10 for DMLab-30, 200M per game on Atari) (Fig. 4, p. 6, Fig. 5, p. 8, p. 7).
- A4: DMLab observations are 96x72 RGB with action repeat 4 and the DMLab settings of App. D (Fig. 3, p. 5, App. D, pp. 17-18).
- A5: Atari observations and hyperparameters of App. G; hyperparameters tuned with A3C and a shallow network on six games (App. G, pp. 21-22).
- A6: Atari evaluation is 200 episodes per game, each starting with 1 to 30 no-ops (p. 7, p. 8, Table 4, p. 8).
- A7: DMLab-30 is scored as mean human-normalised score capped at 100% per task, over 500 test episodes per task, reporting the best score per architecture (Sec. 5.3.1, p. 7, Table 3, p. 7).
- A8: The compared hardware: Nvidia P100 learner GPUs and the CPU counts of Table 1 (Table 1, p. 5).
- A9: Multi-task agents are trained and tested on the same set of tasks and are not told which task they are in (reader's inference, Sec. 5.3, p. 6).
- A10: There is a β in (0, 1] with E_μ ρ_0 ≥ β, where ρ_0 is the truncated importance weight (Thm. 1, p. 11).
- A11: Finite state and action spaces with a tabular value representation (Thm. 2, p. 12).

## Claims

- C1: In the tabular case, the V-trace operator has a unique fixed point, the value of a policy between μ and π set by ρ̄, and is a contraction; online V-trace converges to it under infinite visitation and Robbins-Monro step sizes; c̄ affects speed, not the fixed point [A1, A2, A10, A11] (Thm. 1, p. 11, Thm. 2, p. 12).
- C2: IMPALA reaches 250,000 frames/s (shallow model, 500 CPUs, 1 P100, batch 128), over 30 times single-machine A3C; on one machine with 48 actors and a GPU it gets 21K and 24K frames/s on two DMLab tasks, above the A3C and batched A2C rows [A4, A8] (Table 1, p. 5, p. 1).
- C3: On 5 DMLab tasks (shallow model), batched A2C or IMPALA reaches the best final return on all 5; IMPALA beats synchronous batched A2C on 2 and is more robust than A3C across 24 hyperparameter combinations [A1, A3, A4] (Sec. 5.2.1, p. 5, Fig. 4, p. 6).
- C4: Without replay V-trace is best on 3 of 5 DMLab tasks; with 50% replayed data it is best on 4 of 5, and it is the only correction that improves on every task when replay is added [A1, A2, A3, A4] (Table 2, p. 6, Sec. 5.2.2, p. 6).
- C5: DMLab-30 mean capped human-normalised test score: A3C deep 23.8%, IMPALA shallow 37.1%, IMPALA-Experts deep 44.5%, IMPALA deep 46.5%, deep with PBT 49.4%, deep PBT with 8 learners 49.1% [A3, A4, A7, A9] (Table 3, p. 7).
- C6: On DMLab-30 the deep residual IMPALA beats the shallow one in final score and throughout training (46.5% vs 37.1%; shallow ran 210 actors, deep 150) [A3, A4, A7, A9] (Sec. 5.3.1, p. 7, Fig. 5, p. 8, Table 3, p. 7).
- C7: Multi-task training on DMLab-30 beats per-task experts (49.4% vs 44.5%), with positive transfer on language and laser tag tasks per the authors; experts got no per-task hyperparameter tuning, and the 49.4% agent used PBT [A3, A4, A7, A9] (Sec. 5.3.1, p. 7, Table B.1, p. 14).
- C8: IMPALA with 1 learner takes about 10 hours to reach the performance A3C approaches after 7.5 days (deep model, DMLab-30); 8 learner GPUs raise deep-model throughput from 30K to 210K frames/s [A4, A8] (p. 7, Fig. 6, p. 8).
- C9: Atari-57 experts, median / mean human-normalised: A3C shallow 54.9 / 285.9%, A3C deep 117.9 / 503.6%, IMPALA shallow 93.2 / 466.4%, IMPALA deep 191.8 / 957.6%; Reactor median 187% [A3, A5, A6] (Table 4, p. 8).
- C10: On both Atari and DMLab the deep residual network scores higher than the shallow one, on Atari with either algorithm (A3C or IMPALA) [A3, A4, A5, A6, A7] (p. 8, Table 3, p. 7, Table 4, p. 8).
- C11: One IMPALA deep agent trained on all 57 Atari games at once (200M frames per game, 11.4B total, PBT of 24, all 18 actions) reaches 59.7% median and 176.9% mean human-normalised score, competitive with shallow A3C experts (54.9% median) vs 191.8% for deep IMPALA experts [A3, A5, A6, A9] (p. 7, Table 4, p. 8, App. G, p. 21).
- C12: The shallow IMPALA Atari experiment completes 200M frames in under an hour [A5, A8] (p. 8).
- C13: Using the V-trace value v_next in the policy-gradient target performs better than the baseline V(x_next), both for the top 3 runs and averaged over the sweep [A1, A3, A4] (App. E.3, Fig. E.3, Fig. E.4, p. 20).
- C14: IMPALA is more data efficient than A3C-based agents and "more robust to hyperparameter values and network architectures, allowing it to make better use of deeper neural networks" [A1, A3, A4, A5, A6, A7] (Sec. 1, p. 1, Table 3, p. 7, Table 4, p. 8).

## Implementation notes

- Residual block order is pre-activation: ReLU, conv, ReLU, conv, then add the block input (source: Fig. 3, p. 5).
- Padding is not stated; "same" padding is assumed below, giving 12x9x32 = 3456 features at 96x72 into the FC layer (source: assumption).
- Receptive field of one unit after the third section: 141 pixels, jump 8, larger than the 96x72 input; the shallow net's is 20 pixels, jump 8 (source: assumption: reader's computation from Fig. 3).
- Deep encoder cost: about 98k conv weights and 0.89M in the FC layer; about 51M conv multiply-accumulates at 96x72, about 370M at 224x224 and 560M at 320x240, where the flattened features (25,088 and 38,400) would need 6.4M and 9.8M FC weights (source: assumption: reader's computation; the paper reports only total parameters and frame rates).
- "Same" padding is consistent with the paper's 1.6M total: about 0.98M conv and FC weights plus the LSTM 256 (source: assumption: reader's check against Fig. 3).
- DMLab-30 reward clipping is asymmetric: 0.3 min(tanh r, 0) + 5 max(tanh r, 0); single tasks clip to [-1, 1] (source: App. D.1, p. 17, Table D.3, p. 18).
- The loss is summed, not averaged, over batch and time, which the learning-rate scale depends on (source: Table D.1, p. 17).
- PBT: 20M-frame burn-in; copy when another member is over 5% better in absolute score; each parameter perturbed by 1.2 or 1/1.2 with 33% probability (source: App. F, p. 20).
- Code: github.com/deepmind/scalable_agent (source: Abstract, p. 1; not read).

## Limitations / open questions

- The shallow-versus-deep comparisons change depth, residual blocks, pooling, kernel sizes and channels together; no ablation separates them (reader's observation, Fig. 3, p. 5).
- The paper's descriptions of the shallow net conflict: Fig. 3 (p. 5) draws 2 conv layers, while p. 7
  says the Atari shallow net, equivalent to that of Mnih et al. 2016, has three. Not resolved here
  (that paper, arXiv 1602.01783, was not read).
- Evidence for C14's architecture half (reader's reading and arithmetic): the paper runs no sweep over
  architectures. In Table 4 the deep-minus-shallow gain is larger for IMPALA than for A3C, by mean
  (491.2 vs 217.7 points) and by median (98.6 vs 63.0).
- DMLab-30 and Table 3 report the best score per architecture from a sweep or population (Table 3, p. 7); no seed variance is given.
- The paper studies no representation property: nothing on what the encoder keeps or discards, on style, or on unseen games or visuals (reader's observation).
- No encoder-only or decoder results: features are trained only through the RL losses (reader's observation, Sec. 4, p. 4).

## Related

- related [[mnih2015human]]: DQN's 3-conv encoder and Atari preprocessing lineage; IMPALA's Atari preprocessing follows Mnih et al. 2016 (A3C).
- related [[zambaldi2018relational]]: relational agents trained with this actor-learner setup.
- related [[hafner2024mastering]]: later single-configuration agent evaluated on DMLab and Atari.
- related [[he2016deep]]: residual networks; for its deep model this paper cites He et al.'s 2016 identity-mappings follow-up, not this one.
- uses [[jaderberg2017population]]: PBT tunes learning rate, entropy cost and RMSProp ε (App. F, p. 20).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
