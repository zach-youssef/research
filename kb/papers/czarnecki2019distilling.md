---
id: czarnecki2019distilling
title: Distilling Policy Distillation
authors: [Wojciech Marian Czarnecki, Razvan Pascanu, Simon Osindero, Siddhant M. Jayakumar, Grzegorz Świrszcz, Max Jaderberg]
year: 2019
venue: AISTATS 2019
url: https://arxiv.org/abs/1902.02186
arxiv: 1902.02186
doi:
pdf_sha256: c55eff62973cca7f7675fd2282c238c5ed3596a1e10ffceb2b9ef20dd9097376
tags: [distillation, policy-distillation, actor-critic, theory, sampling-distribution, grid-world]
area: rl-algorithms
area2: game-agents
status: read
read: 2026-12-05
---

# Distilling Policy Distillation

<!-- Read: arXiv v1 (6 Feb 2019), all 17 pages with appendices A-D. The "M." in Jayakumar's name is
from the arXiv metadata; the PDF omits it. Venue: the p. 1 footer
("to be presented at AISTATS 2019") and arXiv's comment. arXiv licence: nonexclusive-distrib 1.0;
this note paraphrases. -->

## TL;DR

Unifies policy-distillation updates (who samples, per-step loss, intrinsic reward). Student-driven
cross-entropy updates are not gradient fields and can oscillate with rewards; proposes corrected
variants and critic-based ones. Evidence is tabular policies on random grid worlds only.

## Problem

Many policy-distillation formulations are used (teacher, student or mixed trajectories; per-step or
trajectory-level KL) and small differences change the objective optimised (Sec. 1, p. 1).

## Method

General update: `E_q[Σ_t -∇log πθ(a_t|τ_t) R̂_t + ∇ℓ(πθ, V_πθ, τ_t)]`, with sampling policy q,
per-step auxiliary loss ℓ and a reward-like term r̂ summed into R̂ (Eq. 1, Sec. 3, p. 2). π is the
teacher, πθ the student, `H×(p||q)` cross-entropy.

Taxonomy (Table 1, p. 3); "+R" adds the environment reward to r̂ (not defined for Teacher distill
or Teacher V reward):

| name | q | ℓ | r̂_i | gradient field? |
|---|---|---|---|---|
| Teacher distill | π | H×(π‖πθ) | 0 | yes |
| On-policy distill | πθ | H×(π‖πθ) | 0 | no |
| Entropy regularised | πθ | 0 | log π(a_i) | yes |
| N-distill (new) | πθ | H×(π‖πθ) | −H×(π‖πθ) at step i+1 | yes |
| Exp. entropy regularised (new) | πθ | H×(πθ‖π) | log π(a_{i+1}) | yes |
| Teacher V reward (new) | πθ | 0 | r_i + V_π(τ_{i+1}) − V_πθ(τ_i) | yes |

Critic-based variants (Sec. 4, pp. 7-8):
- V-gated cloning: `ℓ = H×(π||πθ)·[V_π(s) − V_πθ(s) > 0]`.
- TD + V_π: actor-critic TD(1) that bootstraps from the teacher's value function.
- Intrinsic reward `r̂^V = V_π(τ_{t+1}) − V_π(τ_t) + r_t`.

Experiments (Sec. 3.2, p. 5, App. A, pp. 11-13): random 20×20 grid worlds, 4 moves, walls and
terminal rewards, transition noise 0.1, episode termination probability 0.01 per step, γ = 0.99,
1,000 sampled MDPs, 30k optimisation steps. Policies are one logit per (observation, action).
Teachers are Q-learning (ε = 0.1; A2C teacher in App. B).

A rule-of-thumb flowchart picks a method from: evaluate outside the teacher's states?, need
convergence guarantees?, speed?, teacher strong?, teacher has V? (Fig. 1, p. 2). Its "No" to the
first question picks Teacher distill; preferred solutions are Teacher distill, Exp. entropy
regularised (± R) and Teacher V reward.

## Assumptions

- A1: Finite MDPs with finite state and action sets (Sec. 2, p. 2)
- A2: Policies are tabular: separate parameters per state or observation (Sec. 3.1, p. 4,
  App. A.5, p. 12)
- A3: The student policy is strongly stochastic (every action has non-zero probability) and
  episodes terminate (Prop. 1, p. 4)
- A4: The teacher's action distribution π(a|s) is available at any state the sampling policy visits
  (reader's inference, Table 1, p. 3)
- A5: Ground-truth or accurately estimated teacher (and student) value functions are available
  (Sec. 4, p. 7)
- A6: Random grid-world MDPs with discrete movement actions (App. A.1-A.2, pp. 11-12)
- A7: Q-learning or A2C teachers, by default greedy and so deterministic (App. A.4, p. 12)

## Claims

- C1: An on-policy update `E_πθ[∇ℓ(τ|θ)]` is not the gradient of any function unless
  `∇ℓ(τ|θ) = α_τ ∇πθ(τ)` almost everywhere; hence per-step cross-entropy distillation on student
  trajectories (as in Kickstarting and Mix&Match), and the usual entropy penalty, are not gradient
  vector fields [A1] (Thm. 1, Sec. 3.1, p. 3, App. C, p. 13)
- C2: With a strongly stochastic tabular student in an episodic finite MDP, the on-policy update
  still converges to the teacher on all reachable states for a per-step loss minimised at the
  teacher that the optimiser can minimise [A1, A2, A3, A4] (Prop. 1, p. 4, App. C, pp. 13-15)
- C3: Once environment rewards are added, on-policy distillation can oscillate and never converge,
  shown on a 7-state MDP where the student shares a parameter across states the teacher tells apart
  [A1, A3] (Fig. 2, Sec. 3.1, p. 4, App. C, p. 15)
- C4: Adding the reward `r̂_t = −ℓ(π(τ_{t+1}) || πθ(τ_{t+1}))` restores a gradient vector field for
  1-step on-policy distillation (N-distill) [A1, A4] (Thm. 2, Sec. 3.1, p. 4, App. C, pp. 15-16)
- C5: Student-driven distillation learns returns fastest: on average about 3× fewer steps than
  teacher-driven, and about 10× fewer than uniform sampling, to recover full teacher performance
  [A2, A4, A6, A7] (Sec. 3.2, Fig. 3, pp. 5-6)
- C6: Student-driven sampling matches the teacher better than teacher-driven sampling on states
  the student visits and on uniformly weighted states; teacher-driven wins only on KL measured under
  the teacher's own state distribution; uniform sampling matches best over the whole state space but
  converges very slowly [A2, A4, A6, A7] (Sec. 3.2, Fig. 3, pp. 5-6)
- C7: The student-driven speed-up over teacher-driven shrinks to nothing as the teacher becomes more
  uniform (higher temperature) [A2, A4, A6, A7] (Sec. 3.2, Fig. 3, pp. 5-6)
- C8: Reward-only entropy-regularised distillation (r̂ = log π) collapses as the action set grows
  from 4 to 4,000 (extra actions that do not move the agent), while per-step on-policy distillation
  still works [A2, A4, A6] (Sec. 3.3, Fig. 4, p. 6)
- C9: Moving the 1-step part of the entropy term into ℓ (expected entropy regularised) removes that
  variance and recovers the performance of traditional distillation; the authors call it the most
  reliable student-driven method, theoretically and empirically [A2, A4, A6]
  (Sec. 3.3, Fig. 4, pp. 6-7)
- C10: Minimising `H×(π||πθ)` replicates the teacher, whereas minimising `H×(πθ||π)` drives the
  student to a deterministic policy on the teacher's most probable action [A1, A4]
  (Sec. 3.3, App. C, p. 6, p. 16)
- C11: With ground-truth values, V-gated cloning (loss at or below the teacher's entropy in every
  state) gives expected return at least the teacher's from the initial states [A1, A4, A5]
  (Prop. 2, p. 7, App. D, p. 17)
- C12: When the teacher's top action is flipped in 25% of states, methods that copy it fully
  saturate around 2-4 points, adding true rewards saturates around 6.5, and V-gating recovers the
  full teacher performance of about 7 [A2, A4, A5, A6, A7] (Sec. 4, Fig. 5, p. 7)
- C13: Actor-critic updates that bootstrap from the teacher's true V_π converge to a policy at
  least as good as the teacher on the initial states [A1, A5] (Prop. 3, p. 8, App. D, p. 17)
- C14: Bootstrapping from the teacher's value does better than just replicating a noisy teacher but
  saturates early if the teacher is weak (a zero value function does very poorly)
  [A2, A5, A6, A7] (Sec. 4.1, Fig. 5, pp. 7-8)
- C15: The teacher-value shaping reward leaves the optimal policy unchanged; with an optimal teacher
  every off-optimal action is penalised at once, with a weak teacher training can slow down
  significantly [A1, A5] (Sec. 4.2, Prop. 4, p. 8)
- C16: In a left/right corridor MDP (T = 5), cloning an optimal teacher is fastest and the V reward
  is much slower yet beats no distillation; with an adversarial policy whose value function is the
  good one, all cloning methods fail while the V reward still learns [A2, A5]
  (Sec. 4.2, Fig. 6, p. 8)

## Implementation notes

- Actor-critic: one full episode per update, learning rate 0.1, tabular V initialised to 0; the
  Q-learning teacher uses learning rate 0.01 for 30k iterations (source: App. A.3-A.4, p. 12).
- Teacher temperature is 0 (greedy, ties split) by default, else Boltzmann on Q (source: App. A.4,
  p. 12).
- Grid generation probabilities: wall 0.1; +10: 0.01; +5: 0.02; −1: 0.1; −5: 0.01; −10: 0.01
  (source: App. A.2, p. 12, solved from its chained equality).
- Weight of the distillation term relative to the RL term: Eq. 1 adds them with no coefficient
  (source: Eq. 1, p. 2).
- With neural-network students, use the direction `H×(π||πθ)` if the teacher's distribution should
  be preserved (source: assumption, from Sec. 3.3, p. 6).

## Limitations / open questions

- All experiments are synthetic grid MDPs with tabular policies; behaviour with deep networks and
  large problems is left as future work (Sec. 5, p. 9).
- No student smaller than the teacher is studied, so nothing here bounds compression loss; nothing
  is multi-task (reader's observation, App. A.5, p. 12).
- Results are learning curves; no tables (Fig. 3-6, pp. 5-8).
- The Teacher V reward is written with V_πθ(τ_i) in Table 1 but V_π(τ_t) in the text
  (Table 1, p. 3, Sec. 4.2, p. 8).
- Reader's reading of the extended corridor plots: for T ≥ 6 with the adversarial teacher, the V
  reward stays far below the no-distillation baseline within 30k iterations (Fig. 9, p. 14).
- Open question: C12 and C16 depend on how the teacher was corrupted; do they hold for a teacher
  that is weak in a systematic way, as a generalist is on some games?

## Related

- related [[mnih2015human]]: cited for Atari agents from pixels (Sec. 1, p. 1).
- related [[espeholt2018impala]]: cited for actor-critic methods (Sec. 1, Sec. 4, p. 1, p. 7).
- related [[howard2017mobilenets]]: cited for distillation as model compression (Sec. 1, p. 1).
- related [[ross2011reduction]]: DAgger, cited for supervised and mixed-trajectory distillation
  (Sec. 1, Fig. 1, Sec. 3.1-3.2, Sec. 4, pp. 1-3, pp. 6-7).
- related [[rusu2016policy]]: the teacher-driven distillation of its taxonomy (Fig. 1, p. 2).
- related [[parisotto2016actor]]: cited for student-driven distillation (Sec. 3.2, p. 5).
- related [[hinton2014distilling]]: cited as the origin of distillation (Sec. 1, p. 1).
- related [[schmitt2018kickstarting]]: analyses its on-policy update, which is not a gradient field
  (Sec. 3.1, p. 3).
- related [[teh2017distral]]: cited for entropy-regularised trajectory-level distillation
  (Sec. 3.3, p. 6).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
