---
id: ross2011reduction
title: A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning
authors: [Stéphane Ross, Geoffrey J. Gordon, J. Andrew Bagnell]
year: 2011
venue: AISTATS 2011
url: https://arxiv.org/abs/1011.0686
arxiv: 1011.0686
doi:
pdf_sha256: 12b032cfd451b8ace4b18145dbe24382d2cbe2eda6b562331bc86799bbaafd5e
tags: [dagger, imitation-learning, no-regret, online-learning, covariate-shift]
area: rl-algorithms
area2:
status: read
read: 2026-12-05
---

# A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning

<!-- Read: arXiv v3 (16 Mar 2011), all 9 pages. Its text matches the PMLR v15 copy (ross11a) apart
from running headers. arXiv licence: nonexclusive-distrib 1.0; this note paraphrases. -->

## TL;DR

DAgger: the expert labels the states the learner visits; aggregate, retrain. With no-regret, some
policy's cost is linear in the horizon if the task cost is (bounded by) the imitation loss, or one
mistake costs O(1) (u); else u can be O(T). Beats prior methods on two games and handwriting.

## Problem

In sequential prediction the learner's actions change its future inputs, breaking the i.i.d.
assumption. Training on expert-visited states lets errors compound, up to T²ε extra cost over T
steps (Sec. 1, p. 1). Earlier fixes train a non-stationary policy (forward training) or a stochastic
mixture (SMILe, SEARN) (Sec. 1, pp. 1-2, Sec. 2.2-2.3, p. 3).

## Method

- Notation: `d_π` is the average state distribution over T steps under π, costs C are in [0, 1],
  J(π) the total T-step cost, ℓ an observed surrogate loss against the expert π* (Sec. 2, p. 2).
- DAgger (Alg. 3.1, p. 4): at iteration i execute `β_i π* + (1 - β_i) π̂_i`, sample T-step
  trajectories, label every visited state with the expert's action, add to the aggregate dataset D,
  train π̂_{i+1} on all of D; return the best π̂_i on validation. This is Follow-The-Leader.
- What is learned from: the expert's chosen actions (not probabilities or values), by any supervised
  learner; the paper says it handles continuous and discrete predictions (Sec. 1, p. 2).
- β schedule: typically β_1 = 1; the parameter-free choice β_i = I(i = 1) (expert only at the first
  iteration) "often performs best in practice"; the alternative is β_i = p^(i-1). The only
  requirement is that the average of β_i goes to 0 (Sec. 3, p. 4).
- The analysis treats each iteration's loss `E_{s~d_πi}[ℓ(s, π)]` as one online-learning round, so
  any no-regret learner works (Sec. 4, pp. 4-5). The L1 distance between the mixed and the pure
  policy's state distributions is at most 2Tβ_i (Lemma 4.1, p. 5).

## Assumptions

- A1: The expert can be queried for its action on any state the learner visits during training
  (Alg. 3.1, p. 4)
- A2: The learner can be executed in the system (or a simulator) repeatedly to collect trajectories;
  the dynamics may be unknown (Sec. 2, p. 2)
- A3: Per-step costs are bounded in [0, 1] and the surrogate ℓ is the 0-1 loss against the expert or
  an upper bound on it (Sec. 2.1-2.2, pp. 2-3)
- A4: ℓ is strongly convex and bounded over the policy class, or the online learner is otherwise
  no-regret (Sec. 3, p. 4, Sec. 4.2, p. 5)
- A5: β_i ≤ (1 - α)^(i-1) for a constant α independent of T (Sec. 3, p. 4)
- A6: Infinitely many sample trajectories at each iteration, so the true loss under d_πi is observed
  (Sec. 3, p. 4)
- A7: Error reduction: for any input distribution, some policy in the class achieves surrogate loss
  ε (Sec. 4.2, p. 5)
- A8: Deviating from the expert for one step raises the expert's cost-to-go by at most u, on states
  the policy reaches (Thm. 2.2, p. 3)
- A9: Trajectories at each iteration are sampled with π_i and the per-step loss is bounded by ℓ_max,
  as the finite-sample martingale bound needs (Sec. 4.2, p. 5)
- A10: The task cost C is the surrogate loss ℓ, or is upper bounded by it (Sec. 3, p. 4)

## Claims

- C1: A policy with 0-1 loss ε on the expert's state distribution has J(π) ≤ J(π*) + T²ε, and the
  bound is tight: some problems give quadratic growth in T [A3] (Thm. 2.1, p. 2)
- C2: A policy with surrogate loss ε under its own state distribution, where one wrong action costs
  at most u in cost-to-go, has J(π) ≤ J(π*) + uTε; u can be O(T) in the worst case, which gives no
  improvement over C1. u ≤ 1 when C is the 0-1 loss to the expert; u = O(1) when the expert recovers
  from the learner's mistakes within a few steps (e.g. a rapidly mixing MDP)
  [A3, A8] (Thm. 2.2, Sec. 2.2, footnote 2, p. 3)
- C3: With N = Õ(T) iterations, some policy π̂ in DAgger's sequence has loss under its own state
  distribution at most ε_N + O(1/T), where ε_N is the best single policy's true loss on the N visited
  distributions [A1, A2, A4, A5, A6] (Thm. 3.1, p. 4)
- C4: If ℓ upper bounds the 0-1 loss to the expert, N = Õ(uT) gives a π̂ in the sequence with
  J(π̂) ≤ J(π*) + uTε_N + O(1) [A1, A2, A3, A4, A5, A6, A8] (Thm. 3.2, p. 4)
- C5: With m = O(1) trajectories per iteration and N = O(T² log(1/δ)), with probability at least
  1-δ some π̂ in the sequence has true loss at most the training loss ε̂_N + O(1/T)
  [A1, A2, A4, A5, A9] (Thm. 3.3, p. 4)
- C6: With m = O(1) and N = O(u²T² log(1/δ)), with probability at least 1-δ some π̂ has
  J(π̂) ≤ J(π*) + uTε̂_N + O(1) [A1, A2, A3, A4, A5, A8, A9] (Thm. 3.4, p. 4)
- C7: For average regret γ_N and non-increasing β_i, some π̂ in the sequence has loss at most
  ε_N + γ_N + (2ℓ_max/N)[n_β + T Σ_{i>n_β} β_i], with n_β the last i where β_i > 1/T
  [A1, A2, A4, A6] (Thm. 4.1, p. 5)
- C8: The finite-sample form of C7 replaces ε_N by ε̂_N and adds ℓ_max sqrt(2 log(1/δ) / (mN)), with
  probability at least 1-δ [A1, A2, A4, A9] (Thm. 4.2, pp. 5-6)
- C9: The guarantees hold for the sequence's best policy under its own distribution, or for a policy
  drawn uniformly from the sequence for a whole T-step run, not necessarily the last one
  [A1, A2, A4, A5, A6] (footnote 3, Sec. 3, p. 4)
- C10: Super Tux Kart steering (human expert, linear ridge regression on image features): training
  only on the expert's trajectories didn't improve with more data; SMILe (α = 0.1) still fell about
  twice per lap after 20 iterations; DAgger (β_i = I(i=1)) almost never fell after 5 and never fell
  after 15 (about 1000 points per iteration) [A1, A2] (Sec. 5.1, Fig. 2, p. 6)
- C11: Super Mario Bros. (planner expert with full game state; linear SVMs on image-grid features),
  difficulty 1: DAgger reached an average distance of 3030 (β_i = 0.5^(i-1)) and 2980
  (β_i = I(i=1)) of roughly 4200-4300 per stage, above SMILe and every SEARN α tried; supervised
  training stagnated; β_i = 0.9^(i-1) converged significantly slower and was still improving after
  20 iterations of 5000 points [A1, A2] (Sec. 5.2, Fig. 4, p. 7)
- C12: OCR handwriting (about 6600 words, over 52,000 characters, 10 folds), greedy left-to-right
  linear SVM: character accuracy 82% with no structure, 83.6% supervised, 85.5% DAgger; SEARN with
  α = 1 or 0.8 did similarly to DAgger, SEARN and SMILe at α = 0.1 significantly worse
  [A1, A2] (Sec. 5.3, Fig. 5, p. 8)
- C13: When the task cost equals or is bounded by the surrogate loss, DAgger's bound gives directly
  J(π̂) ≤ Tε_N + O(1) [A1, A2, A4, A5, A6, A10] (Sec. 3, p. 4)
- C14: If some policy in the class achieves loss ε on any input distribution, DAgger is guaranteed in
  the limit to find a policy with ε loss under its own state distribution, provided the average β_i
  goes to 0 [A1, A2, A4, A6, A7] (Sec. 4.2, p. 5)

## Implementation notes

- Tux features: LAB values of a 25×19 resize of the 800×600 frame; ridge regression, λ = 1e-3;
  steering in [-1, 1] updated at 5 Hz; 20 iterations of 1 lap each (source: Sec. 5.1, footnote 4,
  p. 6).
- Mario: 4 independent linear SVMs (left, right, jump, speed) at 5 Hz, 27,152 binary features,
  λ = 1e-4, SGD; 60 s limit (source: Sec. 5.2, footnote 5, p. 7).
- How the human labels states while the learner drives is not described (interface, reaction time,
  label quality) (source: Sec. 5.1, p. 6).
- The learner is retrained on the whole aggregate each iteration; warm-starting a neural network on
  a growing buffer instead is not covered by the analysis (source: assumption).

## Limitations / open questions

- The reduction is weaker than classification-only reductions: it needs a no-regret method or a
  strongly convex surrogate (Sec. 4.2, p. 5). A neural-network student does not satisfy this
  (reader's remark).
- The finite-sample N (order T²) may be loose; the authors say a refined analysis may need fewer
  iterations or trajectories (Sec. 3, p. 4, Sec. 4.2, p. 6). The two places give the possible
  tighter order differently: Õ(T log(1/δ)) iterations and O(T log(T/δ)) trajectories.
- On OCR, even pure policy iteration is stable, because only the previous-character feature depends
  on the policy, so that task is a weak test of the instability DAgger addresses in general
  (reader's reading of Sec. 5.3, p. 8).
- All experiments use linear learners on hand-made features (Sec. 5, pp. 6-8).
- Open question: for a distilled student, how large is ε_N when the student class is much weaker
  than the teacher, or sees less than the teacher (the Mario planner has the full game state)?

## Related

- none

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
