---
id: grigsby2024amago
title: "AMAGO: Scalable In-Context Reinforcement Learning for Adaptive Agents"
authors: [Jake Grigsby, Linxi "Jim" Fan, Yuke Zhu]
year: 2024
venue: ICLR 2024 (arXiv v4 read)
url: https://arxiv.org/abs/2310.09971
arxiv: 2310.09971
doi:
pdf_sha256: 49ec701a607d80f3a80d9eb03397f28b96ced3485286bf4a319c65af5e0f1a97
tags: [in-context-rl, meta-rl, transformer, off-policy, memory, goal-conditioned, hindsight-relabeling, crafter, popgym]
area: offline-in-context-rl
area2: memory
status: read
read: 2026-11-28
---

# AMAGO: Scalable In-Context Reinforcement Learning for Adaptive Agents

## TL;DR

One long-sequence Transformer over whole rollouts with a shared off-policy actor-critic loss
(multi-gamma, filtered BC); it adapts from its own history, weights frozen. Strong on POPGym,
T-Maze to 10,000 steps, Meta-World ML-1; with hindsight relabeling follows Crafter instructions (62%).

## Problem

In-context RL agents need long memory and long planning horizons; recurrent policies with on-policy
updates scale poorly on both, and off-policy Transformers are unstable and need heavy tuning
(Sec. 1, p. 1; Sec. 3, p. 3-4). Sparse-reward goal-conditioned problems with hard exploration were
out of reach for on-policy in-context agents (Sec. 1, p. 2).

## Method

- Every observation is wrapped in a unified goal-conditioned CMDP format (obs, previous action and
  reward, reset flag, goal tokens, time); a per-domain timestep encoder is the only architecture
  change across domains; one causal Transformer maps the sequence to per-timestep latents that
  feed small actor and critic MLPs (Sec. 4, Fig. 1, p. 2, p. 4).
- Memory is the Transformer's attention over the trajectory so far: context length l equals the
  rollout horizon H by default, so nothing is written to a separate store or summarised
  (Sec. 5, p. 6).
- One sequence model is shared by actor, critics and (no) target sequence model, with a single
  loss and optimizer; the critic is detached from the actor loss (Sec. 4, p. 4; App. A.1, p. 15;
  Eq. 3, p. 16). Each training step is one forward pass.
- Loss: lambda0 L_TD + lambda1 L_PG (+ lambda2 L_FBC), with values scale-normalised by PopArt
  (Eq. 1-3, p. 16; Eq. 4-6, p. 17; Fig. 11, p. 16). REDQ critic ensemble, default 4 (App. A.2, p. 17).
- Filtered BC term: clone replay actions whose advantage estimate is positive (Eq. 4-6, p. 17).
- Multi-gamma: Q-heads for many discount factors in parallel; one is chosen at test time (0.999
  used) (Sec. 4, p. 5; App. A.2, p. 17).
- Exploration noise is annealed within each rollout of H steps and randomised across the parallel
  actors (App. A.2, p. 18; Fig. 13, p. 18).
- Architecture: Normformer-style extra LayerNorms, sigma-Reparam linear layers, Leaky ReLU, Flash
  Attention, motivated by attention entropy collapse (Sec. 4, p. 4-5; App. A.3, p. 18-20; Fig. 16, p. 20).
- Hindsight instruction relabeling: an instruction is a sequence of up to k goal strings; during a
  rollout every goal achieved is logged, h alternative achieved goals are merged in chronological
  order into the instruction, and rewards are recomputed from the start; alternative goals are
  sampled by rarity (Sec. 4, p. 5; Alg. 1, Fig. 17, p. 20-21; App. B, p. 20-21).
- Adaptation is measured as return or success rate in held-out sampled environments over a horizon
  H, with weights frozen; learning curves are meta-training progress, and within-rollout
  adaptation is read off the returns of the first trials (Sec. 3, p. 3; Sec. 5, p. 6-8).

## Assumptions

- A1: Environment parameters (and goals) are sampled from a training distribution and the agent is evaluated on held-out samples of the same family (Sec. 3, p. 3, Sec. 5.2, p. 8).
- A2: Rollouts are short enough for the whole trajectory to fit in one GPU's memory as context (up to 10,000 steps in the paper's tests) (Fig. 5, p. 7, Fig. 29, p. 34).
- A3: The agent interacts online and fills a replay buffer; relabeling needs a checkable sparse success rule for any goal achieved on the way (Sec. 4, p. 5, App. B, pp. 20-21).
- A4: Observations are small vectors, simplified texture ids, or (Crafter pixels) one local egocentric image, not full-resolution frames (Table 3, p. 33, App. C.5, p. 29, p. 32).
- A5: Actions are discrete or low-dimensional continuous (Sec. 3, p. 3, App. C.4, p. 28).
- A6: The goal space is a closed vocabulary of word tokens (Sec. 4, p. 5, App. C.5.1, p. 29).
- A7: Task reward is binary success or a bounded scale, with PopArt normalising values (Sec. 5.2, p. 8, App. A.2, p. 16).
- A8: Each environment's rewards are observed every step and are part of the context (Sec. 3, p. 3).

## Claims

- C1: On 39 POPGym environments AMAGO's standardised mean of the maximum mean episodic return reached during training (MMER, best point, not final return) is about 0.95, above a naive off-policy shared Transformer, the best on-policy baseline per environment and the on-policy GRU; the naive baseline collapses in 9 of 39 environments, which the MMER metric masks [A1, A2, A4, A8] (Fig. 3, Sec. 5.1, p. 6, App. C.1, p. 22).
- C2: In 9 recall-intensive POPGym environments the GRU baseline gets a normalised score of 0.19 against AMAGO's 0.999; swapping AMAGO's trajectory encoder for a GRU, with the rest of the update unchanged, loses the gain [A1, A2, A4, A8] (Fig. 4, Sec. 5.1, pp. 6-7).
- C3: AMAGO learns Passive T-Maze (recall of the first timestep at the last) with context length l = H = 10,000, where the limit reached is GPU memory; the Transformer gives no significant gain on the Active T-Maze variant, which needs credit assignment [A1, A2, A4, A8] (Fig. 5, Sec. 5.1, p. 7, App. C.2, p. 25).
- C4: On Half-Cheetah Velocity (3 episodes, H = 600) AMAGO beats the RL^2, variBAD, BOReL and recurrent off-policy baselines taken from earlier work, though the task needs only short contexts [A1, A4, A5, A8] (Fig. 5, Sec. 5.1, p. 7, App. C.2, p. 24).
- C5: In a Dark Key-to-Door comparison (AMAGO on 9x9 over H = 500; AD on 8x8 from 700 memory-free actor-critic source agents, 50,000 steps each), AMAGO optimises return over the horizon and adapts within the first episodes, while AD converges at roughly the speed of its single-task source agents; swapping AMAGO's Transformer for a GRU fails to progress at l = H = 500 [A1, A2, A4, A8] (Fig. 5, Sec. 5.1, p. 7, Fig. 19-20, App. C.2, p. 24).
- C6: In the Wind meta-RL task (H = 75) the RNN trajectory encoder is slightly more sample-efficient than the Transformer at the same update-to-data ratio [A1, A4, A5, A8] (App. C.2, p. 25).
- C7: On Meta-World ML-1 held-out tasks success is high at every context length tried (8 to 512), with nearly identical training-task performance, but test success decreases slightly at long contexts, which the authors suggest may be overfitting [A1, A4, A5, A8] (Fig. 6, Sec. 5.1, pp. 7-8).
- C8: Training throughput (gradient updates per second, batch 24, one A5000) of AMAGO exceeds that of separated and shared RNN off-policy agents of comparable size at long contexts, and larger models run at longer context; variants without Flash Attention stop at shorter contexts [A2, A4] (Fig. 6, Sec. 5.1, p. 7, Fig. 29, App. D, p. 34).
- C9: On Package Delivery (H = 180) removing memory or relabeling drops success to near the floor and relabeling every trajectory ('relabel all') stays well below full relabeling; multi-gamma lifts final success from about 50% to about 90%; filtered BC helps without multi-gamma and slightly hurts with it [A1, A3, A4, A6, A7] (Fig. 7, Sec. 5.2, p. 8, App. C.3, p. 26).
- C10: On 15x15 MazeRunner (H = 400) the full agent reaches a nearly perfect success rate (91% without position coordinates), above Recurrent PPO (about 55%); on 30x30 (H = 1,000) every relabeling ablation and Recurrent PPO fail, and removing memory gives about half of full success [A1, A3, A4, A5, A7] (Fig. 8, Sec. 5.2, p. 8, App. C.4, pp. 27-28).
- C11: With a random action permutation per environment, only RL^2 among variBAD, HyperX and RL^2 learns at 15x15 (58%); at 30x30 RL^2 is near 0 and AMAGO reaches 68%, so the agent adapts to unseen action dynamics in context [A1, A3, A4, A5, A7] (Fig. 22, App. C.4, p. 28).
- C12: On Crafter with instructions of 1-5 goal strings, full AMAGO succeeds on 62% of randomly generated multi-step instructions in new worlds, against 12% without memory, 27% without relabeling and 24% without access to the full instruction [A1, A3, A4, A6, A7] (Fig. 9, Sec. 5.2, p. 9).
- C13: In Crafter, multi-step relabeling acts as an automatic exploration curriculum: single-goal HER ('w/o Multi-Goal') loses the hard goals (stone pickaxe, coal), and showing only the current step ('w/o Planning') fails to discover them [A1, A3, A4, A6, A7] (Fig. 9, Sec. 5.2, p. 9, Table 1, Fig. 24, App. C.5, p. 30).
- C14: Hindsight relabeling teaches goals never requested in rollouts: with 'wake up' removed from instruction generation the full agent still completes it 99.9% of the time, against 4.5% without relabeling [A1, A3, A6] (Table 1, App. C.5, p. 30, p. 32).
- C15: No variant completes the single-goal 'collect iron' instruction (0.0%, Table 1) or reaches diamond, and the tech-tree instruction bias gives no new discoveries; an 'Expanded' goal space shows partial signs (multi-goal prompts reaching iron about 40% of the time); agents often fail by rushing during nighttime when enemies appear [A1, A3, A4, A6] (Table 1, Fig. 25, App. C.5, pp. 30-32).
- C16: From pixels with a CNN, AMAGO matches the texture-id version on single-goal instructions but loses about 9% on the full instruction distribution (53.9% vs 62.1%) [A1, A3, A4, A6] (Table 2, App. C.5, pp. 32-33).
- C17: Goal importance sampling (rarity-weighted relabeling) shortens the plateaus between discoveries in Crafter, but the variants converge to the same exploration barrier [A1, A3, A4, A6] (Fig. 26-27, App. C.5, p. 31).
- C18: Attention entropy collapse is a failure mode of long off-policy Transformer training: with standard Pre-LN, activations grow over long runs and performance can collapse even before convergence, while Normformer LayerNorms and sigma-Reparam keep them bounded [A2, A4] (Sec. 4, pp. 4-5, App. A.3, pp. 18-19, Fig. 14, p. 19).
- C19: Without PopArt, loss scales depend on the reward scale and the Transformer's gradient norm becomes destructively large, needing clipping; rewards scaled by 10 or 800 change training, while with PopArt the loss scales stay predictable [A4, A7] (Fig. 11, App. A.2, p. 16).
- C20: The default discount-factor ensemble may underweight short horizons: ensembles with smaller gammas improved sample efficiency on BattleshipEasy and AutoencodeHard [A1, A4, A8] (Fig. 18, App. C.1, p. 22).

## Implementation notes

- Transformer sizes (layers, model dim, FF, heads): POPGym 3, 256, 1024, 8; Dark Key-to-Door 3, 1024, 1024, 8; Wind and Passive T-Maze 2, 128, 512, 8; Meta-World 3, 256, 1024, 8; Package Delivery and MazeRunner 3, 128, 512, 8; Crafter 6, 384, 1536, 12 (source: Table 3, p. 33).
- Crafter training: 4 critics (2 in the clipped TD target), context l = H = 2,000, 8 parallel actors, 2,000 epochs, 1,500 gradient updates per epoch, batch 18 trajectories, buffer 20,000 trajectories, lr 1e-4, loss weights 10 / 1 / 0.1 (value / actor / filtered BC), epsilon 1.0 to 0.05 at episode start and 0.8 to 0.01 at the end, annealed over 1M timesteps per actor (source: Table 4, p. 33).
- That is about 8 x 2,000 x 2,000 = 32M Crafter environment steps if each actor collects H steps per epoch (source: assumption, reader's arithmetic on Table 4, p. 33).
- Multi-gamma set for discrete actions: 0.7, 0.9, 0.93, 0.95, 0.98, 0.99, 0.992, ..., 0.9995; continuous: 0.9, 0.95, 0.99, 0.993, 0.996, 0.999 (source: Table 4, p. 33).
- Instruction goals are three-token strings (e.g. make stone sword, travel 50 5), embedded and processed by a small RNN/MLP, then concatenated with the timestep encoder output; Crafter observations are mapped to texture ids and an embedding (source: App. C.5.1, p. 29; App. A.3, p. 19; Table 3, p. 33).
- The goal-importance-sampling details and the Crafter instruction weights are in the authors' code release (source: authors' code https://ut-austin-rpl.github.io/amago/, per App. B, p. 21 and App. C.5.1, p. 29; commit not checked).
- One A5000 GPU per run, at least 3 seeds; POPGym runs take about 8 hours; wall-clock times differ widely across experiments (source: App. D, p. 33).
- AMAGO alternates collecting rollouts and learning; they could run in parallel (source: App. D, p. 33).
- Inference latency per action, the control rate, and behaviour with a context shorter than H in Crafter aren't reported (source: assumption; not in the paper).

## Limitations / open questions

- Sample efficiency was not tuned: the agent is still improving after 15M timesteps on some POPGym environments, and the update-to-data ratio is left at defaults (App. C.1, p. 22; App. D, p. 33-34).
- Meta-World ML-10/45 were only tried briefly: success depends on normalising rewards per domain, which AMAGO doesn't do because it doesn't know the number of tasks (App. C.2, p. 25).
- Crafter's iron and diamond remain unsolved; the paper isn't sure whether the instruction distribution or the goal space is the bottleneck (App. C.5, p. 31-32).
- The comparison with AD changes the environment size (9x9 vs 8x8) and the training signal (end-to-end RL vs imitation of a source algorithm), so the gap isn't a controlled comparison (Fig. 5, p. 7; App. C.2, p. 24).
- Open question: memory here is the full trajectory in context. How does it behave at thousands of steps at 60 fps, and is there a point where writing a summary or an episodic note beats attending to everything?
- Open question: instructions are word-token strings from a closed vocabulary (22 achievements plus travel and place goals), not free-form language, so transfer to natural-language prompts is open.
- Open question: relabeling needs a programmatic success check for any achieved goal, which won't exist for a new game without engineering.

## Related

- related [[laskin2023incontext]]: replicates AD as a contrasting baseline; AMAGO trains the long-context model by end-to-end off-policy RL instead of imitating a source algorithm (Fig. 5, p. 7; Fig. 20, p. 24).
- related [[ni2023decoupling]]: the concurrent Passive/Active T-Maze memory test reused in Fig. 5.
- related [[chen2021decision]]: AMAGO argues for pure RL instead of supervised sequence modelling for decision-making (Sec. 2, p. 3).
- related [[reed2022generalist]]: a generalist sequence-model agent without in-context improvement.
- uses [[vanhasselt2016magnitude]]: PopArt value normalisation, to keep the actor and critic loss scales predictable (App. A.2, p. 16).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
