---
id: laskin2023incontext
title: In-context Reinforcement Learning with Algorithm Distillation
authors: [Michael Laskin, Luyu Wang, Junhyuk Oh, Emilio Parisotto, Stephen Spencer, Richie Steigerwald, DJ Strouse, Steven Hansen, Angelos Filos, Ethan Brooks, Maxime Gazeau, Himanshu Sahni, Satinder Singh, Volodymyr Mnih]
year: 2023
venue: ICLR 2023 (arXiv v1 read)
url: https://arxiv.org/abs/2210.14215
arxiv: 2210.14215
doi:
pdf_sha256: f9809fde046e6ec4f1ad43ffe8007083938990bff7450794bfa4f3d2fe0d8f01
tags: [in-context-rl, meta-rl, transformer, offline-rl, algorithm-distillation, imitation, exploration]
area: offline-in-context-rl
area2:
status: read
read: 2026-11-28
---

# In-context Reinforcement Learning with Algorithm Distillation

<!-- Year/venue: the PDF read is arXiv v1 (25 Oct 2022, "Preprint" header); the ICLR 2023 venue is from the reader's knowledge of the publication, not printed in the PDF. The brief's id suggestion was laskin2022...; the id follows the venue year by docs/knowledge-base.md. -->

## TL;DR

Trains a causal transformer on an RL algorithm's multi-episode learning histories, no return
conditioning. With frozen weights it improves on new tasks in context, in sparse-reward,
combinatorial and pixel mazes, and is more sample-efficient than the A3C/DQN that made the data.

## Problem

Offline policy distillation (Decision Transformer, MGDT, Gato) learns a fixed policy; it doesn't
improve through trial and error, because its data holds no learning progress or its context is far
shorter than an episode (Sec. 1, p. 2). Those methods adapt by fine-tuning weights (MGDT) or by
prompting with an expert demonstration (Gato) (Sec. 1, p. 2). The paper asks whether an RL
algorithm itself can be amortised into a sequence model that learns with weights frozen.

## Method

- Context is the history h_t = (o_0,a_0,r_0,...,o_t,a_t,r_t) across episodes; an "algorithm" is a
  long history-conditioned policy (Eq. 2-3, Sec. 3, p. 4).
- Data: run a gradient-based single-task RL algorithm (UCB, A3C, DQN tried) on many tasks sampled
  from a training distribution, save every learning history (Eq. 5, Sec. 3.1, p. 4).
- Training: negative log-likelihood of each action given the preceding history and the current
  observation (Eq. 6, p. 4). Plain GPT-style causal transformer; random across-episodic subsequences
  of length c < T are sampled because attention is quadratic (Sec. 3.2, p. 5; Alg. 1, p. 5).
- Memory is the context queue only: the transformer's input holds the last c transitions (the
  history), nothing is written elsewhere. At test time the context starts empty and is filled by
  the agent's own interaction, with no demonstration (Sec. 4.3, p. 6).
- Adaptation is measured as return versus environment steps (or episodes) at test time, with
  frozen parameters, averaged over 5 training seeds x 20 evaluation seeds (Sec. 4.3, p. 7).
- Baselines: Expert Distillation (same model, expert-only data), the source algorithm from scratch,
  RL^2 (online, trained 1B steps, used as an approximate upper bound) (Sec. 4.2, p. 6).
- Environments (chosen so that tasks need exploration and episodes are short enough to stack):
  Adversarial Bandit, Dark Room (9x9) and Dark Room Hard (17x17, sparse), Dark Key-to-Door
  (invisible key and door; 81^2 = 6561 tasks), DMLab Watermaze (72x96x3 pixels, 8 actions) (Sec. 4.1,
  p. 5-6; App. A, p. 13).

## Assumptions

- A1: Tasks are drawn from a distribution; the test tasks come from the same family as the training tasks (except the adversarial bandit's reward flip) (Sec. 4.1, p. 5, Alg. 1, p. 5).
- A2: Episodes are short (20 to 50 steps) so several episodes fit in the transformer's context (Sec. 4.1, p. 5, App. A, p. 13).
- A3: The task can't be inferred from a single observation or dense reward and must be learned by exploring; observations are low-dimensional states or one 72x96 image (Sec. 4.1, p. 5, App. A, p. 13).
- A4: A source RL algorithm that learns each training task is available, and its full learning histories are saved (Sec. 3.2, p. 4).
- A5: Actions are discrete (Sec. 4.1, pp. 5-6).
- A6: Rewards are observed at every step and are part of the context (Sec. 3, Fig. 1, p. 1, p. 4).

## Claims

- C1: With weights frozen, AD improves its return in context on Dark Room, Dark Room Hard, Dark Key-to-Door and pixel Watermaze, while Expert Distillation mostly fails to learn in context; AD matches asymptotic RL^2 on the Dark environments and gets within 13% of it on Watermaze [A1, A2, A3, A4, A5, A6] (Fig. 4, Sec. 5, p. 7).
- C2: In the adversarial bandit (reward mostly on odd arms in training, even arms at evaluation), both AD and RL^2 learn the seen distribution in context, and AD also generalises out of distribution nearly as well as UCB, while RL^2 and ED do not [A3, A4, A5, A6] (Fig. 3, Sec. 5, pp. 6-7).
- C3: AD learns on Dark Key-to-Door tasks mostly not seen in training: of about 6.5k tasks fewer than 2k were seen, and it reaches near-optimal return on mostly unseen ones [A1, A2, A3, A4, A5, A6] (Sec. 5, p. 8).
- C4: Distilling a multi-stream distributed source algorithm (A3C with 100 actors, DQN with 16) gives an in-context learner that is more data-efficient than the source, because each actor's history is saved separately; the source still has slightly higher asymptotic performance [A1, A2, A3, A4, A5, A6] (Fig. 4, Sec. 5, pp. 7-8, App. E, p. 15).
- C5: AD trained on one A3C actor's history subsampled every 10th episode (2048 Dark Key-to-Door tasks, 2000 episodes each, giving 200-episode trajectories) still adapts faster than the source algorithm [A1, A2, A3, A4, A5, A6] (Fig. 6, Sec. 5, p. 8, App. I, p. 16).
- C6: Prompting with a partial demonstration (a policy from near-random to near-expert, on Dark Room) lets AD improve it in context until near optimal, faster when the prompt policy is better, while ED only keeps the prompt policy's level [A1, A2, A4, A5, A6] (Fig. 5, Sec. 5, pp. 8-9).
- C7: In-context RL needs a context longer than about one episode: 2-4 episodes are needed for a near-optimal learner on Dark Room per the text (Fig. 7 plots Dark Key-to-Door), with first signs when the context is about one episode [A1, A2, A3, A4, A5] (Fig. 7, Sec. 5, pp. 8-9).
- C8: In-context learning emerges at every transformer size tried (embedding 16-256, 2-10 layers, 1-8 heads); more depth and width, and to a lesser extent heads, help on Dark Key-to-Door [A1, A2, A3, A4, A5] (Fig. 8, App. D, p. 14).
- C9: Generalising to held-out Dark Key-to-Door tasks needs many training tasks: 1, 9 or 18 tasks gave no in-context learning on test tasks, 37-151 gave partial learning, and the best models used 1212 and 2424 tasks (about 18% and 37% of the 6561) [A1, A2, A3, A4, A5] (Fig. 12, App. H, p. 16).
- C10: An LSTM-based AD also learns in context on Dark Key-to-Door, but the transformer is consistently better [A1, A2, A3, A4, A5] (Fig. 14, App. K, pp. 17-18).
- C11: The trained AD's attention spans several earlier episodes, with the reader's reading of the colour-coded reward and restart tokens suggesting attention to them after the context is full [A1, A2, A3, A4] (Fig. 15, App. O, p. 21).
- C12: Regularisation matters for the sparse Dark Room Hard task: label smoothing alpha 0.2 gave the best in-context learning among 0, 0.1, 0.2, 0.3 (as read from the figure; the text says only that it helps up to a point), and random input masking of 0.3-0.5 worked best on Dark Key-to-Door (0.9 clearly worse in the figure) [A3, A4] (Fig. 10, App. F, p. 15, Fig. 13, App. J, p. 17).
- C13: RL^2 with a transformer was no better than an LSTM on Dark Room and less stable, so the paper's RL^2 baselines use the LSTM [A3] (Fig. 11, App. G, pp. 15-16).
- C14: Return conditioning is not used; the paper argues it would not help here since the task must first be found by exploring [A3] (App. B, pp. 13-14).
- C15: The main stated limitation is that most RL environments have long episodes and need more powerful long-horizon sequence models than the ones used [A2] (Sec. 7, p. 10).

## Implementation notes

- Transformer: GPT-style, embedding 64, 4 layers, 4 heads, feed-forward 2048, absolute positions, post-norm, dropout 0.1; attention dropout 0.5 (0 for Dark Room Hard); sequence mask prob 0.3 (0.5 for Dark Room Hard); label smoothing 0.2 for Dark Room Hard only (source: Table 1, p. 18).
- Optimiser: Adam, batch 128, beta 0.9/0.99, grad clip 1, cosine decay from 2e-6 to a peak of 3e-4 (source: Table 2, p. 18).
- Watermaze image encoder: 3 conv blocks (128 channels, kernel 5, stride 2, BatchNorm, ReLU, max-pool 2, dropout 0.2) and a 256-unit linear layer (source: Table 3, p. 19).
- Source algorithms: A3C with 100 actors for Dark environments; Q(lambda) DQN with 16 actors and a ResNet encoder for Watermaze; hyperparameters in Tables 4-5 (source: App. M, p. 19-20).
- Context length used for the main runs, and the token layout (one token per o, a, r, or one per triplet), aren't stated in the text; Fig. 15 (p. 21) shows a 200-step window for 50-step episodes, so about 4 episodes (source: assumption, Fig. 15 caption).
- Evaluation: 1000 episodes for Dark environments, 160 for Watermaze; the learning-history dataset sizes are 2000 histories (Dark Room, Key-to-Door) and 4000 (Watermaze) (source: Sec. 4.3, p. 7; Sec. 5, p. 7).
- Per-step inference time, tokens per step and the control rate aren't reported (source: assumption; not in the paper).
- Code: not released in the paper (source: assumption).

## Limitations / open questions

- Long-episode environments are out of reach with the plain transformer; episodes here are 20-50 steps and the context holds 2-4 of them (Sec. 7, p. 10; App. A, p. 13).
- AD is not claimed to beat the source algorithm's asymptotic performance; the source is slightly higher (Sec. 5, p. 8).
- RL^2 is an online meta-RL baseline with environment access during training, so it isn't a like-for-like comparison (Sec. 4.2, p. 6).
- Atari and OpenAI Gym were avoided because their episodes are long or the task is inferable from observation, so the method is untested there (App. A, p. 13).
- Open question: what the context holds is raw transitions, which grow linearly with steps; there is no writing step or summary. How does this scale to 60 fps play where one episode is thousands of steps?
- Open question: the number of tasks needed for generalisation (about 18-37% of the task space in Key-to-Door, C9) says nothing about open-ended game families.
- Open question: no wall-clock inference latency, so the real-time cost of an across-episodic context is unknown.

## Related

- related [[chen2021decision]]: DT is the prior policy-distillation work AD contrasts with; AD uses a reward-conditioned across-episode context instead of return-to-go (App. B, pp. 13-14).
- related [[reed2022generalist]]: Gato prompts with an expert demonstration; ED is the paper's Gato-like baseline (App. B, p. 13).
- related [[lee2022multigame]]: MGDT adapts new tasks by fine-tuning; the paper contrasts adapting in context (Sec. 1, p. 2).
- related [[ni2023decoupling]]: separates memory length from credit-assignment length for sequence agents.
- related [[bulatov2022recurrent]]: a learned-memory-token alternative to extend a transformer's effective context, relevant to AD's context limit.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
