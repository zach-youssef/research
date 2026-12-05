---
id: vanhasselt2016magnitude
title: Learning values across many orders of magnitude
authors: [Hado van Hasselt, Arthur Guez, Matteo Hessel, Volodymyr Mnih, David Silver]
year: 2016
venue: NeurIPS 2016 (read as arXiv v2)
url: https://arxiv.org/abs/1602.07714
arxiv: 1602.07714
doi:
pdf_sha256: 859cf1049948563f6de5dd9f470e1b05a7426d12a1781f596c2a9edc7fee5f08
tags: [popart, target-normalisation, reward-clipping, atari, double-dqn, value-learning]
area: rl-algorithms
area2:
status: read
read: 2026-12-05
---

# Learning values across many orders of magnitude

## TL;DR

Pop-Art normalises regression targets by running statistics and rescales the last linear layer so
outputs don't change. Double DQN trained per game with Pop-Art on unclipped rewards keeps overall
performance of the clipped agent on 57 Atari games (32 at least as good), with large per-game shifts.

## Problem

Most learners aren't invariant to target scale. Value magnitudes in RL are unknown in advance and
change as the policy changes. DQN clipped rewards and TD errors to [-1, 1] so one step size works
across games, which injects domain knowledge and changes the objective to roughly reward frequency
(Sec. 1, p. 1; Sec. 4, p. 7).

## Method

- Normalised target Y~ = Sigma^-1 (Y - mu); unnormalised output f(x) = Sigma g(x) + mu, with
  g(x) = W h(x) + b a final linear layer on any non-linear h (Eq. 1-2, pp. 2-3). Two parts: ART
  (adapt scale and shift) and POP (preserve outputs) (p. 3).
- ART, scalar case: mu_t = (1-beta_t) mu_{t-1} + beta_t Y_t; nu_t = (1-beta_t) nu_{t-1} +
  beta_t Y_t^2; sigma_t^2 = nu_t - mu_t^2. A floor nu - mu^2 >= eps may help numerically.
  beta_t = 1/t gives full-history statistics, constant beta an exponential average (Eq. 4, p. 4).
- POP: W <- (sigma/sigma_new) W, b <- (sigma b + mu - mu_new)/sigma_new (Prop. 1, p. 3).
- Order per sample (Alg. 1): compute new statistics from Y, rescale W and b, store them, then take
  the SGD step on the normalised error W h + b - (Y - mu)/sigma for theta, W and b; start from
  W = I, b = 0, Sigma = I, mu = 0 (Alg. 1, p. 4).
- Equivalent form (Normalized SGD, Alg. 2): no change to outputs or top-layer updates; lower
  layers' updates are scaled by Sigma^-1 twice, i.e. sigma^-2 for a scalar (Sec. 2.3, p. 5).
- Appendix variants: target std s (sigma = sqrt(nu - mu^2)/s); percentile-based normalisation;
  minibatch updates that average Y and Y^2 over the batch; bias-corrected step
  beta_t = beta / (1 - (1-beta)^t), or a high initial nu (1e4, 1e6); normalising inside the
  network (pp. 10-14).
- Atari: Double DQN with target Y = R + gamma Q(S', argmax_a Q(S', a; theta); theta^-) in three
  versions: unchanged (clipped); no clipping of rewards or TD errors; no clipping plus Pop-Art
  (Eq. 5, p. 7).

**Per-game raw scores** (Table 1, p. 19). The random, human and clipped Double DQN scores are taken from Wang et al. 2016; the Pop-Art agent
is unclipped. All 57 rows are in the paper; the largest shifts and the counts (reader's recount of
all rows): Pop-Art higher on 31 games, tied on 1 (Montezuma's Revenge, 0), lower on 25.

| Game | Random | Human | DDQN | Pop-Art |
|---|---|---|---|---|
| Atlantis | 12850.0 | 29028.1 | 106056.0 | 340076.0 |
| Centipede | 2090.9 | 12017.0 | 5409.4 | 49065.8 |
| Gopher | 257.6 | 2412.5 | 14840.8 | 56218.2 |
| Assault | 222.4 | 742.0 | 5393.2 | 9011.6 |
| Frostbite | 65.2 | 4334.7 | 1683.3 | 3469.6 |
| Video Pinball | 16256.9 | 17667.9 | 309941.9 | 56287.0 |
| Star Gunner | 664.0 | 10250.0 | 60142.0 | 589.0 |
| Breakout | 1.7 | 30.5 | 418.5 | 344.1 |
| Pong | -20.7 | 14.6 | 20.9 | 20.6 |
| Chopper Command | 811.0 | 7387.8 | 5809.0 | 775.0 |
| Wizard of Wor | 563.5 | 4756.5 | 7492.0 | 483.0 |

## Assumptions

- A1: the approximator ends in a linear layer (or has one added), so outputs can be preserved exactly (Eq. 2, p. 3)
- A2: the new scale matrix is non-singular (p. 3)
- A3: statistics are scalar mean and variance updated by the exponential moving average of Eq. 4 (Eq. 4, p. 4)
- A4: updates are plain SGD on a squared loss, as in Algorithms 1 and 2 (Alg. 1, p. 4, p. 5)
- A5: Atari agents are Double DQN, one per game, trained for 200M frames with discount 0.99 (reader's inference, pp. 7-8)
- A6: evaluation takes the best performing agent per game, 100 episodes of up to 30 minutes, epsilon 0.01 and up to 30 no-op starts (p. 7, p. 10)
- A7: main step size and normalisation step size both roughly tuned to 1e-4 for the Pop-Art Atari runs; the paper's sentence may also mean only the normalisation step size is 1e-4 (p. 7)
- A8: the targets are scalar and normally distributed with finite mean and variance (Prop. 4, p. 11)
- A9: the step size follows Eq. 10 with a constant base beta (Prop. 7, p. 13)
- A10: the clipped Double DQN scores are taken from Wang et al. 2016, not from a matched run in this paper (Table 1, p. 19)

## Claims

- C1: Changing the scale and shift together with W and b as above leaves the unnormalised outputs
  exactly unchanged for every input [A1, A2] (Prop. 1, p. 3, p. 14)
- C2: With the Eq. 4 updates, normalised targets are bounded by ±sqrt((1-beta_t)/beta_t) for any
  target distribution; beta = 1e-4 gives (-100, 100) [A3] (Prop. 2, p. 4, pp. 14-15)
- C3: SGD with Pop-Art and Normalized SGD, identically initialised, give identical lower-layer
  parameters and identical outputs for any sequence of non-singular scales and any shifts [A1, A2,
  A4] (Prop. 3, p. 5, pp. 15-16)
- C4: Without normalisation, the SGD update to the lower layers grows quadratically with target
  magnitude (both W and the error scale linearly) [A1, A4] (Sec. 2.3, p. 5)
- C5: In online binary regression with a rare target of 65535 every 1000 samples, Pop-Art has much
  lower RMSE than normalisation without output preservation and than plain SGD (median of 50 runs,
  tuned step sizes); Pop-Art does best with beta 10^-0.5, the non-preserving variant with 10^-4
  [A3, A4] (Sec. 3, pp. 6-7, Fig. 1a, p. 6)
- C6: Over 57 games, 95% of per-game median gradient norms of Double DQN span under two orders of
  magnitude with Pop-Art (about 1 to 20), almost four with clipping, and more than six unclipped
  without Pop-Art [A5, A7] (p. 7, Fig. 1b, p. 6)
- C7: With neither clipping nor Pop-Art there is no single step size suitable for all games: updates are
  far too small on some or too large on others [A5] (p. 7)
- C8: Unclipped Double DQN with Pop-Art is at least as good as clipped Double DQN on 32 of 57
  games; the paper reports the median (+0.4%) and mean (+34%) normalised-score differences as
  positive (see Limitations on the mean) [A5, A6, A7, A10] (p. 8)
- C9: Pop-Art removes the clipping heuristic while retaining overall performance, performing
  slightly better than clipped Double DQN [A5, A6, A7, A10] (Abstract, p. 8)
- C10: Per-game effects are large in both directions: big gains on e.g. Gopher and Centipede, big
  drops on e.g. Video Pinball and Star Gunner; Frostbite goes from below 50% to near human level
  [A5, A6, A7, A10] (p. 7, Fig. 1, p. 8)
- C11: Unclipped rewards change the learned behaviour: in Ms. Pac-Man the Pop-Art agent hunts
  ghosts; in Time Pilot it shoots the mothership to advance levels yet scores less in the long run
  than the clipped agent's strategy [A5, A7, A10] (pp. 7-8)
- C12: With normally distributed targets, requiring a fraction p of normalised targets in [-1, 1] is
  equivalent to zero mean and variance s^2 with p = erf(1/(sqrt(2) s)) [A8] (Prop. 4, p. 11)
- C13: The step size beta_t = beta/(1-(1-beta)^t) keeps a constant-beta average's relative data
  weights and removes dependence on the initial value [A9] (Prop. 7, Eq. 10, p. 13)

## Implementation notes

- Normalised score = (agent - random) / |human - random| (source: p. 10)
- Double DQN setup is that of van Hasselt et al. 2016 (AAAI), following [[mnih2015human]]; not
  restated here (source: p. 10, [[vanhasselt2016double]])
- Pop-Art Atari step sizes: read as main and normalisation step size both 1e-4; the sentence can
  also be read as giving only the normalisation one, leaving the main one unstated (source: p. 7)
- Initial statistics, any variance floor and minibatch form used in the Atari runs are not stated
  (source: assumption)
- Binary regression: 16 binary inputs, 3 hidden layers of 10 tanh units, inputs uniform in
  0..2^10-1, step sizes grid {1e-5, 10^-4.5, ..., 1}; best alpha 10^-3.5 (SGD), 10^-2.5 (Art and
  Pop-Art) (source: Sec. 3, p. 6)
- To normalise a Q-network, apply Pop-Art to the final linear layer and the target network's
  outputs consistently, unnormalising before the max and bootstrap (source: assumption)
- Licence: arXiv non-exclusive distribution licence 1.0; this note paraphrases only
  (source: https://arxiv.org/abs/1602.07714)

## Limitations / open questions

- Whether mean and variance is the uniformly best normalisation is left open (p. 5).
- The agents are myopic (discount 0.99), one reason given for sensible behaviour with lower scores
  (p. 8).
- Some games do worse unclipped because the problem itself changes (p. 8).
- The goal is stated as removing clipping, not improving the state of the art (p. 7).
- Internal inconsistency: Table 1 does not reproduce the +34% mean. Reader's computation from all
  57 rows with the p. 10 formula: median difference +0.4 points (matches), mean about -256 points,
  because Video Pinball's difference is about -17,977 points while Fig. 1 draws it near -1600%.
  Without Video Pinball the other 56 average about +60 points (p. 8, Fig. 1, p. 8, Table 1, p. 19).
- Reader's computation, not reported by the paper: median human-normalised score from Table 1 is
  about 118% for clipped Double DQN and 99% for Pop-Art; games at or above 100% are 33 and 28. So
  "slightly better" rests on per-game differences, not on the median of scores (Table 1, p. 19).
- Internal inconsistency: Eq. 5 writes S_t inside Q where the next state S_{t+1} is meant; Method
  writes S' (reader's correction) (Eq. 5, p. 7).
- The clipped Double DQN baseline is not rerun here (scores from Wang et al. 2016), so the
  comparison is not a matched ablation (Table 1, p. 19).
- Checked against [[wang2016dueling]] (reader's comparison, all 57 rows): the random, human and
  Double DQN columns equal its 30 no-op Table 2 (its DDQN column), Video Pinball included. "Clipped"
  here means reward clipping; that column is its "Single" agent, without the gradient-norm clipping
  of its "Single Clip" (Table 1, p. 19).
- The baseline's evaluation epsilon is not stated by [[wang2016dueling]]. If its no-op DDQN column is
  the tuned Double DQN of [[vanhasselt2016double]] (not stated; assumed in that note), that agent
  evaluates with 0.001 against this paper's 0.01, so the two may not be evaluated alike (reader's
  inference, p. 10).
- Internal inconsistency: Eq. 3 writes sigma_t where the variance sigma_t^2 is meant (Eq. 3, p. 4).
- Explanation of the +34% (reader's computation): [[wang2016dueling]] normalises Video Pinball as
  score / human, without subtracting random. Doing the same for that one game (difference -1436
  points, near Fig. 1's -1600%) gives a mean difference of +33.9 and leaves the median at +0.4
  (Table 1, p. 19). With the p. 10 formula the mean is about -256.
- No seeds or variance are reported for the Atari scores (reader's observation).
- No ablation on Atari of normalisation without output preservation (reader's observation).
- Open question: how Pop-Art compares with clipping for policy-gradient or distillation students
  on a single game; the multi-task follow-up [[hessel2019popart]] trains no single-game agent.

## Related

- uses [[mnih2015human]]: DQN, its reward and TD-error clipping, and the score normalisation.
- uses [[vanhasselt2016double]]: the Double DQN learner and setup.
- uses [[wang2016dueling]]: source of the random, human and clipped Double DQN scores in Table 1.
- related [[hessel2019popart]]: extends this to per-task value heads in a multi-task
  actor-critic, updating the statistics after the gradient step.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
